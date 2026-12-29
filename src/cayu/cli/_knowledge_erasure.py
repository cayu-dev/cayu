"""`cayu knowledge delete ENTRY_ID --hard`: erase an entry for good, from a running agent, a
Cayu Cloud Agent or a local store, after showing what goes and what stays.

What is shown goes to stderr and the result to stdout, so `--json` output is one document.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

from cayu.cli._output import OutputIsDatabase, output_destination, terminal_safe

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli.store_targets import SessionStoreTarget

SCHEMA_VERSION = "cayu.knowledge.erasure.v1"
_OLDER_CAYU = "runs a Cayu that can't erase knowledge; deploy it with a newer Cayu."


def add_knowledge_delete_parser(commands: Any) -> None:
    from cayu.cli._control_plane_actions import add_action_target_options
    from cayu.cli._knowledge_flags import _add_local_store_options
    from cayu.cli.knowledge import _revision

    delete = commands.add_parser(
        "delete",
        help="Erase a knowledge entry for good, with --hard.",
        description=(
            "Erase a knowledge entry for good: every revision, its chunks, evidence and "
            "relations, every flag about it, and recall staged for an agent that repeats it. It says first what goes and what stays (the "
            "sessions that hold the text, entries and proposals that may quote it) and asks "
            "for the entry's id. It works for an entry of any status and needs full access. To "
            "only take an entry out of use, `cayu knowledge archive` it. If a run is cut "
            "short, run it again: it finishes what is left."
        ),
    )
    delete.add_argument("entry_id")
    delete.add_argument(
        "--hard",
        action="store_true",
        required=True,
        help="Required: say that the entry is erased, not archived. It can't be undone.",
    )
    delete.add_argument(
        "--revision",
        type=_revision,
        help="Erase only if the entry is still at this revision.",
    )
    delete.add_argument(
        "--sha256",
        metavar="DIGEST",
        help=(
            "Erase only the entry whose digest --dry-run showed. An erased id can be used "
            "again, so give it with --yes when you may run the command twice."
        ),
    )
    delete.add_argument(
        "--reason",
        help=(
            "Why it is erased, kept with the record of the erasure. Don't repeat what you are "
            "erasing here."
        ),
    )
    delete.add_argument(
        "--vacuum",
        action="store_true",
        help=(
            "With --sqlite: rewrite the database's file afterwards, so that no old copy of the "
            "text stays in it. Writers wait while it runs, and it needs free space for a copy "
            "of the data. For an entry that is already erased it only does this."
        ),
    )
    mode = delete.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Show what would go and stay; change nothing."
    )
    mode.add_argument("--yes", action="store_true", help="Don't ask for the entry's id.")
    add_action_target_options(delete)
    _add_local_store_options(delete)


class _Api:
    """Erases through a Cayu server's routes."""

    old_copies = (
        "Old copies may still be in the agent's database files until the database is "
        "rewritten (SQLite's VACUUM, PostgreSQL's VACUUM FULL), and in its logs and backups."
    )

    def __init__(self, api: CayuApi) -> None:
        self._api = api

    def preview(self, entry_id: str) -> dict[str, Any]:
        view = self._page(entry_id, None)
        after = view["leaves"].pop("next_reader_session")
        while after is not None:
            page = self._page(entry_id, after)["leaves"]
            view["leaves"]["reader_sessions"] += page["reader_sessions"] or []
            after = page["next_reader_session"]
        return view

    def _page(self, entry_id: str, after: str | None) -> dict[str, Any]:
        from cayu.cli._cloud_agent_api import CayuApiError

        try:
            if after is None:
                # Which address serves the agent, from a route every Cayu has: an older one
                # doesn't serve the next, and that must not send the erasure elsewhere.
                self._api.get("/app", resource="agent")
            view = self._api.get(
                f"/knowledge/{quote(entry_id, safe='')}/erasure",
                query=None if after is None else {"sessions_after": after},
                resource="knowledge",
            )
        except CayuApiError as exc:
            if exc.category == "unsupported" and exc.status_code in (404, 405):
                raise CayuApiError(
                    "unsupported", f"{self._api.description} {_OLDER_CAYU}"
                ) from None
            raise
        if (
            not isinstance(view, dict)
            or type(view.get("revision")) is not int
            or type(view.get("sha256")) is not str
            or not isinstance(view.get("removes"), dict)
            or not isinstance(view.get("leaves"), dict)
        ):
            raise CayuApiError("not_cayu", f"{self._api.description} returned an invalid answer.")
        self._api.ensure_safe_output(view)
        return view

    def erase(self, view: dict[str, Any], reason: str | None) -> dict[str, Any]:
        entry_id = view["entry_id"]
        body: dict[str, Any] = {
            "expected_revision": view["revision"],
            "expected_sha256": view["sha256"],
        }
        if reason is not None:
            body["reason"] = reason
        result = self._api.mutate(
            f"/knowledge/{quote(entry_id, safe='')}/erase", body, resource="knowledge"
        )
        if not isinstance(result, dict) or type(result.get("old_copies_may_remain")) is not bool:
            from cayu.cli._cloud_agent_api import CayuApiError

            raise CayuApiError("outcome_unknown", "The erasure returned an invalid receipt.")
        return result

    def close(self) -> None:
        self._api.close()


class _LocalStore:
    """Erases in the database ``--sqlite`` or ``--postgres`` names."""

    def __init__(self, target: SessionStoreTarget) -> None:
        self._target = target
        self.old_copies = (
            "Old copies may still be in the database's file; run this again with --vacuum to "
            "rewrite it. Its backups keep theirs."
            if target.postgres_dsn is None
            else "Old copies may still be in the database's files until its tables are "
            "rewritten (VACUUM FULL), and in its write-ahead log, replicas and backups."
        )

    def preview(self, entry_id: str) -> dict[str, Any]:
        from cayu.cli._knowledge_flags import _open_local_stores
        from cayu.cli._task_readers import _session_store
        from cayu.cli.session import _redact_sensitive
        from cayu.knowledge._erasure_view import knowledge_erasure_view

        async def read() -> dict[str, Any]:
            knowledge, notices, scope, _ = await _open_local_stores(self._target, read_only=True)
            sessions: Any = _session_store(self._target)
            deliveries = None
            try:
                deliveries = _work_contexts(self._target, read_only=True)
                view: dict[str, Any] | None = None
                after = None
                while view is None or after is not None:
                    page = await knowledge_erasure_view(
                        knowledge,
                        entry_id,
                        notices=notices,
                        sessions=sessions,
                        work_contexts=deliveries,
                        access_scope=scope,
                        redact=_redact_sensitive,
                        sessions_after=after,
                    )
                    after = page["leaves"].pop("next_reader_session")
                    if view is None:
                        view = page
                    else:
                        view["leaves"]["reader_sessions"] += page["leaves"]["reader_sessions"]
                return view
            except KeyError:
                raise ValueError("Knowledge entry not found.") from None
            finally:
                if deliveries is not None:
                    await deliveries.close()
                await sessions.close()
                await notices.close()
                await knowledge.close()

        return asyncio.run(read())

    def erase(self, view: dict[str, Any], reason: str | None) -> dict[str, Any]:
        from cayu.cli._knowledge_flags import _local_person, _open_local_stores
        from cayu.cli.session import _redact_sensitive
        from cayu.knowledge.erasure import erase_knowledge_entry
        from cayu.knowledge.records import KnowledgeRevisionConflict

        by = _local_person()

        async def run() -> dict[str, Any]:
            knowledge, notices, scope, _ = await _open_local_stores(self._target, read_only=False)
            deliveries = None
            try:
                deliveries = _work_contexts(self._target, read_only=False)
                result = await erase_knowledge_entry(
                    knowledge,
                    view["entry_id"],
                    expected_revision=view["revision"],
                    expected_sha256=view["sha256"],
                    notices=notices,
                    work_contexts=deliveries,
                    erased_by=by,
                    reason=_redact_sensitive(reason),
                    access_scope=scope,
                    every_status=True,
                )
            finally:
                if deliveries is not None:
                    await deliveries.close()
                await notices.close()
                await knowledge.close()
            return result.model_dump(mode="json")

        try:
            return asyncio.run(run())
        except KnowledgeRevisionConflict:
            raise ValueError("The entry changed since it was shown; nothing was erased.") from None
        except Exception as exc:
            return self._cut_short(view, exc)

    def _cut_short(self, view: dict[str, Any], exc: Exception) -> dict[str, Any]:
        """The result of an erasure that failed after the entry went, with why in
        ``unfinished``. Raises ``exc`` when the entry is still there."""

        from cayu.cli.session import _safe_error

        try:
            now = self.preview(view["entry_id"])
        except Exception:
            now = None
        if now is not None and now["erased"]:
            return {
                "entry_id": view["entry_id"],
                "entry_erased": not view["erased"],
                "flags_erased": max(0, view["removes"]["flags"] - now["removes"]["flags"]),
                "proposals": now["erased_proposals"],
                "old_copies_may_remain": True,
                "unfinished": _safe_error(str(exc), self._target.postgres_dsn),
            }
        if now is not None and now["sha256"] == view["sha256"]:
            raise exc
        raise ValueError(
            "Whether the entry was erased is unknown, and old copies of it may remain. Run the "
            "command again: it finishes what is left, or says that the entry is already erased. "
            f"What went wrong: {exc}"
        ) from exc

    def _merge_index(self) -> None:
        """Drop what an earlier deletion only marked in the full-text index, which VACUUM
        copies as it is. It erases no entry."""

        from cayu.storage import SQLiteKnowledgeStore

        path = self._target.sqlite_path
        assert path is not None

        async def merge() -> None:
            store = SQLiteKnowledgeStore(path)
            try:
                await store.merge_index()
            finally:
                await store.close()

        asyncio.run(merge())

    def vacuum(self, *, merge_index: bool) -> dict[str, Any]:
        """Rewrite the SQLite file. An ``error`` or ``note`` says that old copies can remain."""

        from cayu.cli.storage import _vacuum_after_prune

        path = str(self._target.sqlite_path)
        try:
            if merge_index:
                self._merge_index()
            return _vacuum_after_prune(path)
        except Exception as exc:
            # Whatever fails here, the entry is erased already, so its result is still due.
            return {"path": path, "error": str(exc)}

    def close(self) -> None:
        pass


def _work_contexts(target: SessionStoreTarget, *, read_only: bool) -> Any:
    """The store of the recall staged for agents, in the local database."""

    from cayu.storage.migrations import SchemaMode

    if target.postgres_dsn is None:
        from cayu.storage.work_context_sqlite import SQLiteAgentWorkContextStore

        return SQLiteAgentWorkContextStore(
            cast("Any", target.sqlite_path),
            schema_mode=SchemaMode.VALIDATE,
            read_only=read_only,
        )
    from cayu.storage.work_context_postgres import PostgresAgentWorkContextStore

    return PostgresAgentWorkContextStore(
        target.postgres_dsn, schema_mode=SchemaMode.VALIDATE, read_only=read_only
    )


def _open(args: argparse.Namespace) -> _Api | _LocalStore:
    from cayu.cli._control_plane_actions import open_action_api
    from cayu.cli.store_targets import resolve_session_store_target

    if args.vacuum and args.sqlite is None:
        raise ValueError(
            "--vacuum rewrites a local SQLite file, so it needs --sqlite. Nothing was erased."
        )
    if args.vacuum and args.dry_run:
        raise ValueError("--vacuum rewrites the file, which --dry-run can't show.")
    if args.sqlite is None and args.postgres is None:
        return _Api(open_action_api(args))
    if args.server_url is not None or args.application is not None:
        raise ValueError(
            "--sqlite and --postgres name a local store; they can't be combined with "
            "--server-url or --application."
        )
    return _LocalStore(resolve_session_store_target(sqlite=args.sqlite, postgres=args.postgres))


def _goes(view: dict[str, Any]) -> list[str]:
    """What the erasure removes besides the entry's own rows."""

    removes = view["removes"]
    receipts = removes["activation_receipts"]
    return [
        f"{removes['flags']} flag(s) about it, settled ones too",
        *_deliveries_go(removes["recall_deliveries"]),
        *([f"{receipts} activation receipt(s), which repeat it"] if receipts else []),
        *(
            f"maintenance proposal {one}, which repeats it"
            for one in removes["maintenance_proposals"]
        ),
    ]


def _deliveries_go(deliveries: dict[str, int] | None) -> list[str]:
    if deliveries is None:
        return []
    said = []
    if deliveries["acknowledged"]:
        said.append(
            f"{deliveries['acknowledged']} recall delivery(s) staged with it that a worker "
            "has accepted"
        )
    if deliveries["waiting"]:
        others = deliveries["waiting_with_other_entries"]
        said.append(
            f"{deliveries['waiting']} unacknowledged recall delivery(s) staged with it"
            + (f", {others} of them with other entries too" if others else "")
            + " (a worker that claimed one may already hold a copy)"
        )
    return said


def _nothing_left(view: dict[str, Any]) -> bool:
    removes = view["removes"]
    return view["erased"] and not (
        removes["flags"]
        or any((removes["recall_deliveries"] or {}).values())
        or removes["activation_receipts"]
        or removes["maintenance_proposals"]
    )


def _described(view: dict[str, Any]) -> list[str]:
    """What the erasure does, for a person to read before they confirm it."""

    entry_id, removes, leaves = view["entry_id"], view["removes"], view["leaves"]
    if view["erased"]:
        gone = (
            "was pruned when it expired"
            if view["removals"][-1]["kind"] == "expired"
            else "is already erased"
        )
        left = "nothing" if _nothing_left(view) else "; ".join(_goes(view))
        lines = [f"Knowledge entry {entry_id} {gone}. What is left goes: {left}."]
    else:
        entry = view["entry"]
        title = "" if entry["title"] is None else f" ({entry['title']})"
        lines = [
            f"Knowledge entry {entry_id}{title}, {entry['status']}, revision {view['revision']}, "
            f"in namespace {entry['namespace']}.",
            f"Its digest, for --sha256: {view['sha256']}",
            "Erased for good, with no way back:",
            f"  {removes['revisions']} revision(s) with their text",
            f"  {removes['chunks']} chunk(s), {removes['evidence']} evidence record(s), "
            f"{removes['relations']} relation(s)",
            *(f"  {one}" for one in _goes(view)),
        ]
    lines.append("Not erased:")
    readers = leaves["reader_sessions"]
    for what, ids in (
        (
            "Entries it replaced, which may hold the same text; erase each the same way",
            leaves["replaced_entries"],
        ),
        (
            "Entries that propose to change it, or that it proposed to change, which may hold "
            "the same text; erase each the same way",
            leaves["change_entries"],
        ),
        ("Entries made from it or citing it, which may hold its text", leaves["derived_entries"]),
        ("Linked entries, which may quote it", leaves["linked_entries"]),
        ("Maintenance proposals made from it, which may quote it", leaves["maintenance_proposals"]),
        ("Sessions the entry came from, which hold the text", leaves["source_sessions"]),
        (
            "Sessions that were shown it, and those forked or started from them or from one it "
            "came from, which may hold the text",
            readers,
        ),
    ):
        if ids:
            lines += [f"  {what}:", *(f"    {one}" for one in ids)]
    if removes["maintenance_proposals"]:
        lines.append("  Whatever wrote a proposal, a session or a program, keeps what it has.")
    if view["erased"]:
        lines.append(
            "  Which sessions the entry came from and which entries were linked to it went with "
            "it, so this can't name them."
        )
    if readers is None:
        lines.append("  Sessions that were shown it: this session store can't say which.")
    return [
        *lines,
        "  `cayu session delete` deletes sessions by label, task or agent.",
        "This can't be looked up, so check it yourself:",
        "  Sessions with a tool of your own that read the store without recording what it "
        "showed, and forks of a session that was deleted.",
        *(
            [
                "  Recall deliveries staged for an agent, which can hold the whole text: this "
                "Agent names no store for them."
            ]
            if removes["recall_deliveries"] is None
            else []
        ),
        "  Entries and proposals outside the namespace and labels you can see here.",
        "  Flags about other entries, other entries that say the same in their own words, "
        "artifacts, eval cases, exports, backups, logs and what the model provider keeps.",
        "  A running session keeps the text in its context, and the model may propose it "
        "again: what the store remembers of a rejected entry is erased too.",
        "  Receipts keep hashes made from the entry; someone who guesses a short text can "
        "confirm the guess with one.",
    ]


def _confirmed(entry_id: str) -> None:
    if not sys.stdin.isatty():
        raise ValueError(
            "There is no terminal to ask on; nothing was erased. Read what goes with --dry-run, "
            "then pass --yes."
        )
    print("Type the entry's id to erase it: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip() != entry_id:
        raise ValueError("That isn't the entry's id; nothing was erased.")


def _outcome(result: dict[str, Any], old_copies: str, removes: dict[str, Any]) -> str:
    entry_id = result["entry_id"]
    if "unfinished" in result:
        return (
            f"Knowledge entry {entry_id} is erased from the store, but not everything about it "
            f"may be: {result['unfinished']}. Run the command again to finish. {old_copies}"
        )
    rest = [
        f"{count} {what}"
        for count, what in (
            (result["flags_erased"], "flag(s)"),
            (result["deliveries_erased"] or 0, "recall delivery(s)"),
            (len(removes["maintenance_proposals"]), "maintenance proposal(s)"),
            (removes["activation_receipts"], "activation receipt(s)"),
        )
        if count or what == "flag(s)"
    ]
    if result["entry_erased"]:
        said = f"Knowledge entry {_joined([entry_id, *rest])} are erased from the store."
    elif result["flags_erased"] or len(rest) > 1:
        said = f"Knowledge entry {entry_id} was already gone; {_joined(rest)} are erased now."
    else:
        said = f"Knowledge entry {entry_id} was already erased from the store; nothing was left."
    vacuum = result.get("vacuum")
    if vacuum is None:
        return f"{said} {old_copies}" if result["old_copies_may_remain"] else said
    trouble = vacuum.get("error") or vacuum.get("note")
    if trouble is None:
        return (
            f"{said} The database's file is rewritten without old copies; its backups keep theirs."
        )
    return (
        f"{said} Old copies may still be in the database's file, which could not be fully "
        f"rewritten: {trouble}. Stop what has the database open and run this again with --vacuum."
    )


def _joined(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _run(args: argparse.Namespace, target: _Api | _LocalStore) -> int:
    def show(text: str, stream: Any) -> None:
        print(terminal_safe(text), file=stream)

    def finish(key: str, value: dict[str, Any], lines: Callable[[], list[str]]) -> None:
        if args.output_format == "json":
            payload = {"schema_version": SCHEMA_VERSION, key: value}
            print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        else:
            for line in lines():
                show(line, sys.stdout)

    view = target.preview(args.entry_id)
    if args.revision is not None and args.revision != view["revision"]:
        raise ValueError(
            f"The entry is at revision {view['revision']}, not {args.revision}; nothing was erased."
        )
    # The digest of an entry that is gone since finishes its erasure; the store refuses it
    # when what is left was pruned, which nobody was shown.
    finishes = view["erased"] and args.sha256 is not None and not args.sha256.startswith("gone-")
    if args.sha256 not in (None, view["sha256"]) and not finishes:
        raise ValueError(
            "The entry isn't the one with that digest: it changed, or it was erased and another "
            "was created under its id. Nothing was erased."
        )
    if args.dry_run:
        finish("preview", view, lambda: _described(view))
        return 0
    nothing_left = _nothing_left(view)
    if nothing_left:
        result = {
            "entry_id": args.entry_id,
            "entry_erased": False,
            "flags_erased": 0,
            "deliveries_erased": None if view["removes"]["recall_deliveries"] is None else 0,
            "proposals": view["erased_proposals"],
            "old_copies_may_remain": view["old_copies_may_remain"],
        }
    else:
        for line in _described(view):
            show(line, sys.stderr)
        if not args.yes:
            _confirmed(args.entry_id)
        result = target.erase({**view, "sha256": args.sha256 or view["sha256"]}, args.reason)
    unfinished = "unfinished" in result
    if args.vacuum and isinstance(target, _LocalStore) and not unfinished:
        # An erasure merges the index itself.
        vacuum = target.vacuum(merge_index=nothing_left)
        remains = "error" in vacuum or "note" in vacuum
        result = {**result, "vacuum": vacuum, "old_copies_may_remain": remains}
    finish("result", result, lambda: [_outcome(result, target.old_copies, view["removes"])])
    # The entry is erased, but not all that was asked for.
    return 1 if unfinished or (args.vacuum and result["old_copies_may_remain"]) else 0


def run_knowledge_delete(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli._control_plane_actions import _output_aliases_input
    from cayu.cli.session import _safe_error

    target = None
    try:
        if _output_aliases_input(args):
            print("error: output must not refer to an input file.", file=sys.stderr)
            return 1
        with output_destination(args.output, database=args.sqlite):
            try:
                target = _open(args)
                return _run(args, target)
            except OSError:
                raise
            except Exception as exc:
                # Drivers and SQLite raise types of their own.
                error: dict[str, Any] = {}
                message = _safe_error(str(exc), args.postgres)
                if isinstance(exc, CayuApiError):
                    error = {"category": exc.category}
                    if exc.category == "outcome_unknown":
                        message = (
                            "Whether the entry was erased is unknown. Run the command again: it "
                            "finishes what is left, or says that the entry is already erased."
                        )
                    elif exc.detail:
                        message = exc.detail
                if args.output_format == "json":
                    print(
                        json.dumps(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "error": {"message": message, **error},
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    print(f"error: {terminal_safe(message)}", file=sys.stderr)
                return 1
    except OutputIsDatabase as exc:
        print(f"error: {terminal_safe(str(exc))}; nothing was erased.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"error: {terminal_safe(str(exc))}; run the command again to finish or to see that "
            "the entry is erased.",
            file=sys.stderr,
        )
        return 1
    finally:
        if target is not None:
            target.close()
