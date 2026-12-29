"""Where `cayu budget` reads and settles calls: a local store, a server or a Cloud Agent.

All three give the rows of ``late_charge_row``. Only a server has the application's
providers, so only it can ask one what a call was charged.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol

from cayu.cli._read_targets import ReadTarget

if TYPE_CHECKING:
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._cloud_agent_call import AgentSignIn
    from cayu.storage import PostgresBudgetLedger, SQLiteBudgetLedger

_CHARGES = "/budgets/request-charges"


class BudgetSource(Protocol):
    async def page(
        self,
        *,
        scope: str,
        key: str | None,
        provider: str | None,
        request_id: str | None = None,
        include_settled: bool,
        cursor: str | None,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], str | None]: ...

    async def settle(
        self, call: dict[str, Any], *, amount: Decimal | None, reason: str
    ) -> dict[str, Any]: ...

    async def ask(self, call: dict[str, Any]) -> dict[str, Any]: ...

    async def close(self) -> None: ...


class _Store:
    def __init__(self, ledger: SQLiteBudgetLedger | PostgresBudgetLedger) -> None:
        self._ledger = ledger

    async def page(
        self,
        *,
        scope: Any,
        key: str | None,
        provider: str | None,
        request_id: str | None = None,
        include_settled: bool,
        cursor: str | None,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], str | None]:
        from cayu.budgets.request_charge_reads import LateRequestChargeCursor, late_charge_row

        page = await self._ledger.list_late_request_charges(
            scope=scope,
            key=key,
            provider_name=provider,
            request_id=request_id,
            include_settled=include_settled,
            after=None if cursor is None else LateRequestChargeCursor.from_text(cursor),
            limit=limit,
        )
        following = None if page.next_cursor is None else page.next_cursor.text()
        return [late_charge_row(call) for call in page.entries], following

    async def settle(
        self, call: dict[str, Any], *, amount: Decimal | None, reason: str
    ) -> dict[str, Any]:
        from cayu.cli._knowledge_flags import _local_person

        settled = await self._ledger.settle_request_charge(
            reservation_id=call["reservation_id"],
            request_id=call["request_id"],
            amount=amount,
            settled_by=_local_person(),
            reason=reason,
        )
        return settled.model_dump(mode="json")

    async def ask(self, call: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("A store alone has no provider to ask. Use --server-url or --application.")

    async def close(self) -> None:
        await self._ledger.close()


class _Api:
    def __init__(self, api: CayuApi, sign_in: AgentSignIn | None = None) -> None:
        self._api = api
        self._sign_in = sign_in

    async def page(
        self,
        *,
        scope: str,
        key: str | None,
        provider: str | None,
        request_id: str | None = None,
        include_settled: bool,
        cursor: str | None,
        limit: int = 100,
    ) -> tuple[list[dict[str, Any]], str | None]:
        asked = {
            "scope": scope,
            "key": key,
            "provider": provider,
            "request_id": request_id,
            "include_settled": "true" if include_settled else None,
            "cursor": cursor,
            "limit": str(limit),
        }
        query = {name: value for name, value in asked.items() if value is not None}
        page = self._api.get(_CHARGES, query=query, resource="calls")
        return page["calls"], page["next_cursor"]

    async def settle(
        self, call: dict[str, Any], *, amount: Decimal | None, reason: str
    ) -> dict[str, Any]:
        named = {"amount": None if amount is None else str(amount), "reason": reason}
        return self._api.mutate(_CHARGES + "/settle", _ref(call) | named, resource="call")

    async def ask(self, call: dict[str, Any]) -> dict[str, Any]:
        # Asking twice is safe: the first amount stays.
        return self._api.post(_CHARGES + "/ask", _ref(call), resource="call")

    async def close(self) -> None:
        try:
            self._api.close()
        finally:
            if self._sign_in is not None:
                self._sign_in.close()


def _ref(call: dict[str, Any]) -> dict[str, Any]:
    return {"reservation_id": call["reservation_id"], "request_id": call["request_id"]}


def open_budget_source(target: ReadTarget, *, read_only: bool) -> BudgetSource:
    if target.store is not None:
        return _Store(_open_ledger(target, read_only=read_only))
    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        return _Api(
            CayuApi(
                target.server_url,
                authorization=read_authorization(target.authorization_env),
                timeout_seconds=target.timeout_seconds,
            )
        )
    from cayu.cli._output import note
    from cayu.cli._session_remote import open_cloud_agent

    assert target.application is not None
    api, login = open_cloud_agent(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
    )
    if login.signed_in_as == "operator" and not read_only:
        note(
            "Signed in with the Agent's operator login, so the settlement names no person: "
            f"{login.reason}."
        )
    return _Api(api, login.sign_in)


def _open_ledger(
    target: ReadTarget, *, read_only: bool
) -> SQLiteBudgetLedger | PostgresBudgetLedger:
    from cayu.cli.store_targets import SessionStoreBackend
    from cayu.storage.migrations import SchemaMode

    store = target.store
    assert store is not None
    if store.backend is SessionStoreBackend.SQLITE:
        from cayu.storage import SQLiteBudgetLedger

        assert store.sqlite_path is not None
        if not store.sqlite_path.is_file():
            raise ValueError(f"No SQLite database exists at {store.sqlite_path}.")
        return SQLiteBudgetLedger(
            store.sqlite_path, schema_mode=SchemaMode.VALIDATE, read_only=read_only
        )
    from cayu.storage import PostgresBudgetLedger  # It needs the optional driver.

    return PostgresBudgetLedger(store.postgres_dsn, schema_mode=SchemaMode.VALIDATE)
