"""`cayu inbox delete-notices PREFIX`: erase every notice whose key starts so, from a running
agent, a Cayu Cloud Agent or a local store, after showing which go."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cayu.cli._erasure_command import (
    AGENT_OLD_COPIES,
    add_erasure_options,
    confirm_erasure,
    local_old_copies,
    open_erasure_target,
    print_erasure,
    run_erasure,
    said_of_old_copies,
    vacuum_local_file,
    with_vacuum,
)

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli.store_targets import SessionStoreTarget
    from cayu.notices import NoticeStore

SCHEMA_VERSION = "cayu.notices.erasure.v1"
_OLDER_CAYU = "runs a Cayu that can't erase notices; deploy it with a newer Cayu."


def add_notice_delete_parser(commands: Any) -> None:
    delete = commands.add_parser(
        "delete-notices",
        help="Erase every notice whose key starts with a prefix, for good.",
        description=(
            "Erase the notices whose key starts with PREFIX for good, settled or open, with "
            "what people answered and their earlier occurrences. It shows which go and asks "
            "for the prefix. End the prefix where the name in your keys ends: `customer-7` "
            "also starts the keys of customer 70, `customer-7:` doesn't. Stop the application "
            "raising such notices first. It needs full access. If a run is cut short, run it "
            "again: it finishes what is left."
        ),
    )
    delete.add_argument("prefix", metavar="PREFIX")
    add_erasure_options(delete, what="the prefix")


class _Api:
    """Erases through a Cayu server's routes."""

    old_copies = AGENT_OLD_COPIES

    def __init__(self, api: CayuApi) -> None:
        self._api = api

    def page(self, prefix: str, after: str | None) -> dict[str, Any]:
        from cayu.cli._cloud_agent_api import CayuApiError

        query = {"prefix": prefix} if after is None else {"prefix": prefix, "after": after}
        try:
            if after is None:
                # Which address serves the agent, from a route every Cayu has: an older one
                # doesn't serve the next, and that must not send the erasure elsewhere.
                self._api.get("/app", resource="agent")
            view = self._api.get("/notices/erasure", query=query, resource="notices")
        except CayuApiError as exc:
            if exc.category == "unsupported" and exc.status_code in (404, 405):
                raise CayuApiError(
                    "unsupported", f"{self._api.description} {_OLDER_CAYU}"
                ) from None
            raise
        if (
            not isinstance(view, dict)
            or not isinstance(view.get("notices"), list)
            or type(view.get("old_copies_may_remain")) is not bool
        ):
            raise CayuApiError("not_cayu", f"{self._api.description} returned an invalid answer.")
        self._api.ensure_safe_output(view)
        return view

    def erase(self, view: dict[str, Any]) -> dict[str, Any]:
        body = {"prefix": view["prefix"]}
        result = self._api.mutate("/notices/erase", body, resource="notices")
        if not isinstance(result, dict) or type(result.get("notices_erased")) is not int:
            from cayu.cli._cloud_agent_api import CayuApiError

            raise CayuApiError("outcome_unknown", "The erasure returned an invalid receipt.")
        return result

    def close(self) -> None:
        self._api.close()


class _LocalStore:
    """Erases in the database ``--sqlite`` or ``--postgres`` names."""

    def __init__(self, target: SessionStoreTarget) -> None:
        self._target = target
        self.old_copies = local_old_copies(target)

    def _in_store(self, read_only: bool, does: Callable[[NoticeStore], Any]) -> Any:
        from cayu.cli._knowledge_flags import _open_local_stores

        async def run() -> Any:
            knowledge, notices, _, _ = await _open_local_stores(self._target, read_only=read_only)
            try:
                return await does(notices)
            finally:
                await notices.close()
                await knowledge.close()

        return asyncio.run(run())

    def page(self, prefix: str, after: str | None) -> dict[str, Any]:
        from cayu._notice_erasure_view import notice_erasure_view

        return self._in_store(
            True, lambda notices: notice_erasure_view(notices, prefix, after=after)
        )

    def erase(self, view: dict[str, Any]) -> dict[str, Any]:
        """The result, with why in ``unfinished`` when it failed after some notices went."""

        from cayu._notice_erasure_view import erase_notices_with_prefix
        from cayu.cli.session import _safe_error

        prefix = view["prefix"]
        try:
            return self._in_store(False, lambda notices: erase_notices_with_prefix(notices, prefix))
        except Exception as exc:
            try:
                left = {one["key"] for one in _previewed(self, prefix)["notices"]}
            except Exception:
                raise ValueError(
                    "Whether notices were erased is unknown, and old copies of them may remain. "
                    "Run the command again: it finishes what is left, or says that none is left. "
                    f"What went wrong: {exc}"
                ) from exc
            erased = sum(one["key"] not in left for one in view["notices"])
            if not erased:
                raise
            return {
                "prefix": prefix,
                "notices_erased": erased,
                "old_copies_may_remain": True,
                "unfinished": _safe_error(str(exc), self._target.postgres_dsn),
            }

    def vacuum(self) -> dict[str, Any]:
        return vacuum_local_file(self._target)

    def close(self) -> None:
        pass


def _open(args: argparse.Namespace) -> _Api | _LocalStore:
    from cayu.cli.store_targets import SessionStoreTarget

    target = open_erasure_target(args)
    return _LocalStore(target) if isinstance(target, SessionStoreTarget) else _Api(target)


def _previewed(target: _Api | _LocalStore, prefix: str) -> dict[str, Any]:
    view = target.page(prefix, None)
    after = view.pop("next_notice")
    while after is not None:
        page = target.page(prefix, after)
        view["notices"] += page["notices"]
        after = page["next_notice"]
    return view


def _described(view: dict[str, Any]) -> list[str]:
    notices = view["notices"]
    if not notices:
        return [f"No notice's key starts with {view['prefix']}."]
    counts = Counter(one["status"] for one in notices)
    return [
        f"{len(notices)} notice(s) whose key starts with {view['prefix']}, for good "
        f"({', '.join(f'{count} {status}' for status, count in sorted(counts.items()))}):",
        *(f"  {one['key']}  {one['status']}" for one in notices),
        "Their text goes, with what people answered and their earlier occurrences.",
        "Not erased:",
        "  Sessions and programs that read a notice or its answer keep what they have.",
        "  Backups, exports, logs and what a notice was forwarded to keep what they have.",
    ]


def _run(args: argparse.Namespace, target: _Api | _LocalStore) -> int:
    view = _previewed(target, args.prefix)
    if args.dry_run:
        print_erasure(args, SCHEMA_VERSION, "preview", view, lambda: _described(view))
        return 0
    if view["notices"]:
        confirm_erasure(args, _described(view), args.prefix, what="the prefix")
        result = target.erase(view)
    else:
        result = {
            "prefix": args.prefix,
            "notices_erased": 0,
            "old_copies_may_remain": view["old_copies_may_remain"],
        }
    unfinished = "unfinished" in result
    if args.vacuum and isinstance(target, _LocalStore) and not unfinished:
        result = with_vacuum(result, target.vacuum())

    def outcome() -> list[str]:
        count = result["notices_erased"]
        if unfinished:
            return [
                f"{count} notice(s) whose key starts with {args.prefix} are erased from the "
                f"store, but some may be left: {result['unfinished']}. Run the command again to "
                f"finish. {target.old_copies}"
            ]
        said = (
            f"{count} notice(s) whose key starts with {args.prefix} are erased from the store."
            if count
            else f"No notice's key starts with {args.prefix}; nothing was erased."
        )
        return [said_of_old_copies(said, result, target.old_copies)]

    print_erasure(args, SCHEMA_VERSION, "result", result, outcome)
    # Notices are erased, but not all that was asked for.
    return 1 if unfinished or (args.vacuum and result["old_copies_may_remain"]) else 0


def run_notice_delete(args: argparse.Namespace) -> int:
    return run_erasure(
        args,
        open_target=lambda: _open(args),
        run=lambda target: _run(args, target),
        schema_version=SCHEMA_VERSION,
        unknown=(
            "Whether all the notices were erased is unknown. Run the command again: it "
            "finishes what is left, or says that none is left."
        ),
        again="run the command again to finish or to see that none is left",
    )
