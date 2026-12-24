"""Atomic bound reservations should settle against the publishable request identity."""

import asyncio
from decimal import Decimal

from tests.core.test_budget_binding import _binding

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets.billing import BillingIdentity
from cayu.providers import ModelProvider, ModelStreamEvent
from cayu.vaults import REDACTED_SECRET
from cayu.vaults.redaction import SecretRedactor


def test_bound_model_reconciles_with_normalized_request_evidence():
    tenant = "billing-workload-value"

    class Provider(ModelProvider):
        name = "provider"

        async def billing_identity_for_request(self, request):
            return BillingIdentity(
                provider_name=self.name,
                resource_id=request.model,
                request_evidence={"tenant": tenant},
            )

        async def stream(self, request):
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed(
                {"finish_reason": "stop", "usage": {"input_tokens": 1, "output_tokens": 1}}
            )

    class Receiver:
        async def resolve_budget_binding(self, *, request):
            return _binding()

    async def scenario():
        app = CayuApp(
            budget_binding_receiver=Receiver(),
            enable_common_root_budget_binding=True,
            secret_redactor=SecretRedactor(tenant),
            enable_logging=False,
        )
        app.register_provider(Provider(), default=True)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        request = RunRequest(
            agent_name="assistant",
            session_id="bound-model-identity",
            messages=[Message.text("user", "hello")],
        )
        async for _ in app.run(request):
            pass
        events = await app.session_store.load_events(request.session_id)
        (reserved,) = [e for e in events if e.type is EventType.BUDGET_RESERVED]
        (completed,) = [e for e in events if e.type is EventType.MODEL_COMPLETED]
        (evidence,) = completed.payload["budget_settlements"]
        assert evidence["billing_identity"]["request_evidence"]["tenant"] == REDACTED_SECRET
        record = await app.budget_ledger.load_reservation(reserved.payload["reservation_id"])
        assert record.dispatch_id is not None
        assert record.status == "reconciled", events[-1].payload.get("error")
        assert record.actual_amount == Decimal("0.000002")
        assert record.billing_identity.request_evidence["tenant"] == REDACTED_SECRET
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(scenario())
