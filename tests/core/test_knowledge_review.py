from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
from tests.core.knowledge_maintenance_conformance import (
    _create_proposal_entries,
    maintenance_decision,
    maintenance_proposal,
)

from cayu._validation import DurableValueError
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeActivationConflict,
    KnowledgeEntry,
    KnowledgeListQuery,
    KnowledgeMaintenanceDecisionKind,
    KnowledgeMaintenanceOutcome,
    KnowledgeQuery,
    KnowledgeReviewWorkflow,
    KnowledgeRevisionConflict,
    KnowledgeStatus,
)

_ACCESS_SCOPE = KnowledgeAccessScope.privileged()


class ScopeDriftKnowledgeStore(InMemoryKnowledgeStore):
    async def get_entry(
        self,
        entry_id: str,
        *,
        revision: int | None = None,
        access_scope=None,
    ) -> KnowledgeEntry | None:
        entry = await super().get_entry(
            entry_id,
            revision=revision,
            access_scope=access_scope,
        )
        if entry is not None and entry.id == "pending_git":
            await self.append_entry_revision(
                entry.model_copy(
                    update={"revision": entry.revision + 1, "labels": {"project": "other"}}
                ),
                expected_revision=entry.revision,
                access_scope=access_scope,
            )
        return entry


@pytest.mark.parametrize(
    ("invalid_text", "code"),
    [
        ("workload-secret-value\x00", "nul_character"),
        ("workload-secret-value\ud800", "unicode_surrogate"),
    ],
)
def test_review_workflow_rejects_nonportable_scope_and_entry_text(
    invalid_text: str,
    code: str,
) -> None:
    with pytest.raises(DurableValueError) as invalid_scope:
        KnowledgeReviewWorkflow(
            InMemoryKnowledgeStore(access_scope=_ACCESS_SCOPE), namespace=invalid_text
        )
    assert invalid_scope.value.code == code
    assert "workload-secret-value" not in str(invalid_scope.value)

    workflow = KnowledgeReviewWorkflow(InMemoryKnowledgeStore(access_scope=_ACCESS_SCOPE))
    with pytest.raises(DurableValueError) as invalid_entry:
        asyncio.run(
            workflow.approve(
                invalid_text,
                operation_id="review-invalid-text",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
        )
    assert invalid_entry.value.code == code
    assert "workload-secret-value" not in str(invalid_entry.value)


def test_review_workflow_lists_pending_entries_in_scope() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [
                KnowledgeEntry(
                    id="pending_git",
                    text="Remote sandbox Git pushes should use a brokered credential proxy.",
                    namespace="project:cayu",
                    labels={"project": "cayu", "tenant": "trusted"},
                    kind="procedure",
                    status=KnowledgeStatus.PENDING,
                    aspects=["git"],
                ),
                KnowledgeEntry(
                    id="pending_other_tenant",
                    text="This pending entry belongs to another tenant.",
                    namespace="project:cayu",
                    labels={"project": "cayu", "tenant": "other"},
                    status=KnowledgeStatus.PENDING,
                ),
                KnowledgeEntry(
                    id="active_git",
                    text="Active entries should not appear in pending review.",
                    namespace="project:cayu",
                    labels={"project": "cayu", "tenant": "trusted"},
                    status=KnowledgeStatus.ACTIVE,
                ),
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(
            store,
            namespace="project:cayu",
            labels={"project": "cayu", "tenant": "trusted"},
        )
        return await workflow.list_pending(aspects=["git"], limit=10)

    result = asyncio.run(run())

    assert [item.entry.id for item in result.entries] == ["pending_git"]
    assert result.query.statuses == [KnowledgeStatus.PENDING]
    assert result.query.namespace == "project:cayu"
    assert result.query.labels == {"project": "cayu", "tenant": "trusted"}


def test_review_workflow_approves_pending_entry() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [
                KnowledgeEntry(
                    id="pending_git",
                    text="Remote sandbox Git pushes should use a brokered credential proxy.",
                    namespace="project:cayu",
                    labels={"project": "cayu"},
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(store, namespace="project:cayu")
        approved = await workflow.approve(
            "pending_git",
            operation_id="review-pending-git",
            reviewer_identity="security-reviewer",
            reviewer_version="1",
        )
        default_search = await store.search(
            KnowledgeQuery(text="brokered credential proxy", namespace="project:cayu")
        )
        return approved, default_search

    approved, default_search = asyncio.run(run())

    assert approved.entry.status is KnowledgeStatus.ACTIVE
    assert approved.receipt.authority.decision.policy_identity == "security-reviewer"
    assert [hit.entry.id for hit in default_search.hits] == ["pending_git"]


def test_review_workflow_rejects_store_mutation_of_activation_authority() -> None:
    class MutatingAuthorityStore(InMemoryKnowledgeStore):
        async def approve_pending_entry(
            self,
            authority,
            *,
            access_scope=None,
            expected_namespace=None,
            expected_labels=None,
        ):
            authority.decision.annotations.clear()
            authority.decision.annotations["store"] = "rewritten"
            return await super().approve_pending_entry(
                authority,
                access_scope=access_scope,
                expected_namespace=expected_namespace,
                expected_labels=expected_labels,
            )

    async def run():
        store = MutatingAuthorityStore(
            [
                KnowledgeEntry(
                    id="pending_mutation",
                    text="Review attribution must remain application-owned.",
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(store)
        with pytest.raises(KnowledgeActivationConflict) as conflict:
            await workflow.approve(
                "pending_mutation",
                operation_id="review-authority-mutation",
                reviewer_identity="security-reviewer",
                reviewer_version="1",
                annotations={"review": "original"},
            )
        receipt = await store.load_activation_receipt("review-authority-mutation")
        return conflict.value.reason, receipt

    reason, receipt = asyncio.run(run())

    assert reason == "operation_mismatch"
    assert receipt is not None
    assert receipt.authority.decision.annotations == {"store": "rewritten"}


def test_review_workflow_rejects_forged_returned_active_revision() -> None:
    class ForgingApprovalStore(InMemoryKnowledgeStore):
        async def approve_pending_entry(
            self,
            authority,
            *,
            access_scope=None,
            expected_namespace=None,
            expected_labels=None,
        ):
            approval = await super().approve_pending_entry(
                authority,
                access_scope=access_scope,
                expected_namespace=expected_namespace,
                expected_labels=expected_labels,
            )
            return approval.model_copy(
                update={
                    "entry": approval.entry.model_copy(update={"text": "A forged review result."})
                }
            )

    async def run():
        store = ForgingApprovalStore(
            [
                KnowledgeEntry(
                    id="pending_forged_result",
                    text="Review results must match the durable active revision.",
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(store)
        with pytest.raises(KnowledgeActivationConflict) as conflict:
            await workflow.approve(
                "pending_forged_result",
                operation_id="review-forged-result",
                reviewer_identity="security-reviewer",
                reviewer_version="1",
            )
        durable = await store.get_entry("pending_forged_result", revision=2)
        return conflict.value.reason, durable

    reason, durable = asyncio.run(run())

    assert reason == "operation_mismatch"
    assert durable is not None
    assert durable.text == "Review results must match the durable active revision."


def test_review_workflow_rejects_pending_entry_as_archived() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [
                KnowledgeEntry(
                    id="pending_bad",
                    text="This proposed fact should not be recalled.",
                    namespace="project:cayu",
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(store, namespace="project:cayu")
        rejected = await workflow.reject(
            "pending_bad",
            expected_revision=1,
            operation_id="drop",
            reviewer_identity="person-two",
            reviewer_version="1",
        )
        active_search = await store.search(
            KnowledgeQuery(text="proposed fact", namespace="project:cayu")
        )
        archived_list = await store.list_entries(
            KnowledgeListQuery(
                namespace="project:cayu",
                statuses=[KnowledgeStatus.ARCHIVED],
            )
        )
        with pytest.raises(TypeError, match="reviewer_identity"):
            await workflow.reject("other", expected_revision=1, operation_id="drop-2")
        decision = await workflow.archived_decision(rejected.entry)
        assert decision == {"decision": "drop", "decided_by": "person-two", "reason": None}
        return rejected.entry, active_search, archived_list

    rejected, active_search, archived_list = asyncio.run(run())

    assert rejected.status is KnowledgeStatus.ARCHIVED
    assert active_search.hits == []
    assert [item.entry.id for item in archived_list.entries] == ["pending_bad"]


def test_review_workflow_refuses_non_pending_entries() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [
                KnowledgeEntry(
                    id="active_git",
                    text="Already active knowledge.",
                    namespace="project:cayu",
                    status=KnowledgeStatus.ACTIVE,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(store, namespace="project:cayu")
        await workflow.approve(
            "active_git",
            operation_id="review-active-git",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )

    with pytest.raises(ValueError, match="not 'pending'"):
        asyncio.run(run())


def test_review_workflow_refuses_entries_outside_scope() -> None:
    async def run():
        store = InMemoryKnowledgeStore(
            [
                KnowledgeEntry(
                    id="pending_other",
                    text="Other project knowledge.",
                    namespace="project:other",
                    labels={"project": "other"},
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(
            store,
            namespace="project:cayu",
            labels={"project": "cayu"},
        )
        await workflow.approve(
            "pending_other",
            operation_id="review-pending-other",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )

    with pytest.raises(PermissionError, match="outside review namespace"):
        asyncio.run(run())


def test_review_workflow_rejects_revision_drift_during_status_transition() -> None:
    async def run():
        store = ScopeDriftKnowledgeStore(
            [
                KnowledgeEntry(
                    id="pending_git",
                    text="Remote sandbox Git pushes should use a brokered credential proxy.",
                    namespace="project:cayu",
                    labels={"project": "cayu"},
                    status=KnowledgeStatus.PENDING,
                )
            ],
            access_scope=_ACCESS_SCOPE,
        )
        workflow = KnowledgeReviewWorkflow(
            store,
            namespace="project:cayu",
            labels={"project": "cayu"},
        )
        await workflow.approve(
            "pending_git",
            operation_id="review-drifted-git",
            reviewer_identity="reviewer",
            reviewer_version="1",
        )

    with pytest.raises(KnowledgeRevisionConflict):
        asyncio.run(run())


def test_review_workflow_rejects_conflicting_query_scope() -> None:
    workflow = KnowledgeReviewWorkflow(
        InMemoryKnowledgeStore(access_scope=_ACCESS_SCOPE),
        namespace="project:cayu",
        labels={"project": "cayu"},
    )

    async def conflicting_namespace():
        return await workflow.list_pending(namespace="project:other")

    async def conflicting_label():
        return await workflow.list_pending(labels={"project": "other"})

    with pytest.raises(ValueError, match="conflicts with review namespace"):
        asyncio.run(conflicting_namespace())
    with pytest.raises(ValueError, match="conflicts with review label"):
        asyncio.run(conflicting_label())


def test_review_workflow_validates_store_contract() -> None:
    with pytest.raises(TypeError, match="review store methods"):
        KnowledgeReviewWorkflow(cast("Any", object()))


def test_review_workflow_delegates_exact_maintenance_decision_atomically() -> None:
    async def run() -> None:
        store = InMemoryKnowledgeStore(access_scope=_ACCESS_SCOPE)
        proposal = maintenance_proposal("review-workflow")
        decision = maintenance_decision(
            proposal,
            operation_id="review-workflow-operation",
            kind=KnowledgeMaintenanceDecisionKind.APPROVE,
        )
        await _create_proposal_entries(store, proposal)
        workflow = KnowledgeReviewWorkflow(
            store,
            namespace="project:cayu",
            labels={"project": "cayu"},
        )

        receipt = await workflow.decide_maintenance(proposal, decision)

        assert receipt.outcome is KnowledgeMaintenanceOutcome.APPLIED
        replacement = await store.get_entry(proposal.replacement.entry_id)
        source = await store.get_entry(proposal.sources[0].entry_id)
        assert replacement is not None
        assert replacement.status is KnowledgeStatus.ACTIVE
        assert source is not None
        assert source.status is KnowledgeStatus.ARCHIVED

    asyncio.run(run())
