"""The calls that count in full because their charge isn't known, for full-access callers.

`cayu budget` reaches these routes on a running server or a Cloud Agent: it lists such
calls, asks a call's provider now, and settles one by hand. ``ControlPlaneRoles`` keeps
them full-access only: they aren't in the read-and-decide list. An amount given by hand is
recorded with the caller's identity and a reason, and the first amount stays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, cast

from fastapi import HTTPException, Query

from cayu.budgets._pending_charges import PendingCharge
from cayu.budgets.base import BudgetScope
from cayu.budgets.request_charge_reads import LateRequestChargeCursor, late_charge_row
from cayu.budgets.reservation_reads import reservation_read_key
from cayu.server.auth import AuthContext
from cayu.server.contracts import (
    ApiRequestCharge,
    ApiRequestChargePage,
    ApiRequestChargeSettlement,
    RequestChargeRef,
    RequestChargeSettleRequest,
)

if TYPE_CHECKING:
    from fastapi import APIRouter
    from fastapi.params import Depends
    from pydantic import BaseModel

    from cayu.applications import CayuApp
    from cayu.budgets.request_charge_reads import LateRequestCharge

#: Who settled when the server runs without authentication, as for local development.
LOCAL_CALLER = "cayu:trusted-local-development"


def register_budget_routes(
    router: APIRouter,
    cayu_app: CayuApp,
    protected: list[Depends],
    optional_auth_context: Depends,
) -> None:
    auth_default = cast("AuthContext | None", optional_auth_context)

    def shown(call: LateRequestCharge) -> dict[str, Any]:
        """The call as it leaves the server: redacted, with the public session id."""

        session_id = cayu_app.project_session_id_for_exposure(call.record.session_id)
        row = _redacted(cayu_app, ApiRequestCharge, late_charge_row(call))
        return row | {"session_id": session_id}

    def refused(status: int, exc: Exception) -> HTTPException:
        return HTTPException(status, cayu_app.redact_json(str(exc)))

    async def kept_call(ref: RequestChargeRef) -> LateRequestCharge:
        ledger = cayu_app.budget_ledger
        record = await ledger.load_reservation(ref.reservation_id)
        after = None
        while record is not None:
            page = await ledger.list_late_request_charges(
                scope=record.scope,
                key=record.key,
                request_id=ref.request_id,
                include_settled=True,
                after=after,
            )
            for call in page.entries:
                if call.record.reservation_id == ref.reservation_id:
                    return call
            if (after := page.next_cursor) is None:
                break
        raise HTTPException(404, "The budget ledger keeps no such call.")

    @router.get(
        "/budgets/request-charges", response_model=ApiRequestChargePage, dependencies=protected
    )
    async def list_request_charges(
        scope: BudgetScope,
        key: str | None = None,
        provider: str | None = None,
        request_id: str | None = None,
        include_settled: bool = False,
        cursor: str | None = None,
        limit: Annotated[int, Query(ge=1)] = 100,
    ):
        try:
            scope, key = reservation_read_key(scope, key)
        except ValueError as exc:
            raise refused(422, exc) from None
        if scope == "causal" and key is not None:
            # A causal key can be a session's id, which other routes may show as an alias.
            try:
                key = await cayu_app._resolve_public_causal_budget_id(key)
            except ValueError as exc:
                raise refused(409, exc) from None
        try:
            page = await cayu_app.budget_ledger.list_late_request_charges(
                scope=scope,
                key=key,
                provider_name=provider,
                request_id=request_id,
                include_settled=include_settled,
                after=None if cursor is None else LateRequestChargeCursor.from_text(cursor),
                limit=limit,
            )
        except NotImplementedError:
            raise _unsupported() from None
        except ValueError as exc:
            raise refused(422, exc) from None
        return {
            "calls": [shown(call) for call in page.entries],
            "next_cursor": None if page.next_cursor is None else page.next_cursor.text(),
        }

    @router.post(
        "/budgets/request-charges/settle",
        response_model=ApiRequestChargeSettlement,
        dependencies=protected,
    )
    async def settle_request_charge(
        body: RequestChargeSettleRequest, auth_context: AuthContext | None = auth_default
    ):
        try:
            settled = await cayu_app.budget_ledger.settle_request_charge(
                reservation_id=body.reservation_id,
                request_id=body.request_id,
                amount=body.amount,
                settled_by=LOCAL_CALLER if auth_context is None else auth_context.subject,
                reason=cayu_app.redact_json(body.reason),
            )
            # What stands may have been written to the ledger without this application.
            return _redacted(cayu_app, ApiRequestChargeSettlement, settled.model_dump())
        except KeyError:
            raise HTTPException(404, "The budget ledger keeps no such call.") from None
        except NotImplementedError:
            raise _unsupported() from None
        except ValueError as exc:
            raise refused(422, exc) from None

    @router.post(
        "/budgets/request-charges/ask", response_model=ApiRequestCharge, dependencies=protected
    )
    async def ask_for_request_charge(body: RequestChargeRef):
        """Ask the call's provider now, and answer with the call as it counts then."""

        try:
            call = await kept_call(body)
            if call.outcome is None:
                await cayu_app._run_limit_controller.ask_for_charge(
                    PendingCharge(
                        reservation_id=call.record.reservation_id,
                        request_id=call.request_id,
                        provider_name=call.provider_name,
                        counted_amount=call.held,
                    ),
                    call.record.currency,
                )
                call = await kept_call(body)
        except NotImplementedError:
            raise _unsupported() from None
        except ValueError as exc:
            raise refused(422, exc) from None
        except LookupError as exc:
            raise refused(409, exc) from None
        return shown(call)


def _redacted(app: CayuApp, model: type[BaseModel], row: dict[str, Any]) -> dict[str, Any]:
    """``row`` with its text redacted: every field ``model`` declares as a string.

    Amounts, times and states aren't text: a secret that looks like a part of one would
    leave an answer the model refuses. The reservation id is the ledger's own, and the
    next request names the call by it.
    """

    return {
        name: app.redact_json(value)
        if name != "reservation_id" and model.model_fields[name].annotation in (str, str | None)
        else value
        for name, value in row.items()
    }


def _unsupported() -> HTTPException:
    return HTTPException(501, "This budget ledger does not keep pending charges.")
