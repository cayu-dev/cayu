"""Request and prompt text too long for the records that repeat it.

A request's command is copied into every record of its life: controls, admissions,
plans, clarifications and waits. A plan copies its recipient's prompt too. Long text is
stored once, beside the request, and those records carry its digest and length. Which
form a text takes is decided once, by what the longest chain of records needs, so every
record of a request agrees. The request's pruning deletes all of its text.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import TYPE_CHECKING

from cayu.collaboration._contracts import CollaborationContractError
from cayu.collaboration._preparation import contract_bytes
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.sessions._external_content import (
    ExternalContent,
    ExternalContentRef,
    ExternalContentUnavailable,
)

if TYPE_CHECKING:
    from cayu.collaboration._contracts import OperationRef
    from cayu.collaboration.base import _Repository
    from cayu.collaboration.planning import ConfiguredRequestPlanningPolicy, RequestPlanningDecision
    from cayu.collaboration.recipient_preparation import FreshRecipientPreparation
    from cayu.collaboration.requests import CollaborationRequest, RequestCommand
    from cayu.vaults.redaction import SecretRedactor

REQUEST_TEXT_KIND = "collaboration_request"

# A planning stage holds its request command and its preparation twice each, and the
# rest of the row around them. These bounds keep the sum inside one 64 KiB envelope:
# 2 * (10,000 + 19,500) + about 5,200 for a fork, whose stage holds the view selection
# too, and 2 * (10,000 + 14,800) + about 14,800 for a fresh recipient. They choose the
# stored form, so changing one changes the commitments of new requests and policies.
INLINE_COMMAND_BYTES = 10_000
INLINE_FORK_PREPARATION_BYTES = 19_500
INLINE_FRESH_PREPARATION_BYTES = 14_800
#: Shorter text gains nothing from being stored apart, whatever surrounds it.
_MIN_EXTERNAL_BYTES = 512


def _encoded_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8"))


def compact_request(request: CollaborationRequest) -> tuple[CollaborationRequest, str]:
    """A new request with any text worth storing apart named only, and that text."""
    text = request.content
    if type(text) is not str:
        raise CollaborationContractError("A new request requires its complete text.")
    if _encoded_bytes(text) <= _MIN_EXTERNAL_BYTES:
        return request, text
    return request.model_copy(update={"content": ExternalContentRef.of(text)}), text


def stored_command(
    compact: RequestCommand, text: str, *, redactor: SecretRedactor
) -> RequestCommand:
    """Choose the one form in which this new request is kept everywhere."""
    request = compact.intent.request
    if not isinstance(request.content, ExternalContentRef):
        return compact
    size = len(contract_bytes(compact, redactor=redactor)) + _encoded_bytes(text)
    size -= len(contract_bytes(request.content, redactor=redactor))
    if size > INLINE_COMMAND_BYTES:
        return compact
    request = request.model_copy(update={"content": text})
    return compact.model_copy(
        update={"intent": compact.intent.model_copy(update={"request": request})}
    )


def as_stored(request: CollaborationRequest, stored: CollaborationRequest) -> CollaborationRequest:
    """Give a caller's complete request the form its retained one has, to compare them."""
    if type(request.content) is str and isinstance(stored.content, ExternalContentRef):
        if not request.content:
            return request
        return request.model_copy(update={"content": ExternalContentRef.of(request.content)})
    return request


def _compact_preparation(
    preparation: FreshRecipientPreparation, size: int, limit: int, bodies: dict[str, str]
) -> FreshRecipientPreparation:
    body = preparation.request_json
    if type(body) is not str or size <= limit or len(body.encode("utf-8")) <= _MIN_EXTERNAL_BYTES:
        return preparation
    ref = ExternalContentRef.of(body)
    bodies[ref.sha256] = body
    return preparation.model_copy(update={"request_json": ref})


def stored_policy(
    policy: ConfiguredRequestPlanningPolicy, *, redactor: SecretRedactor
) -> tuple[ConfiguredRequestPlanningPolicy, tuple[str, ...]]:
    """The policy as a plan keeps it, and the prompts kept beside the plan's request."""
    from cayu.collaboration.planning import RequestPlanningFork, RequestPlanningFresh

    bodies: dict[str, str] = {}

    def compact(proposal: RequestPlanningDecision) -> RequestPlanningDecision:
        if not isinstance(proposal, (RequestPlanningFresh, RequestPlanningFork)):
            return proposal
        preparation = proposal.preparation
        size = len(contract_bytes(preparation, redactor=redactor))
        if isinstance(proposal, RequestPlanningFork):
            base = _compact_preparation(
                proposal.preparation.base, size, INLINE_FORK_PREPARATION_BYTES, bodies
            )
            changed = proposal.preparation.model_copy(update={"base": base})
        else:
            changed = _compact_preparation(
                proposal.preparation, size, INLINE_FRESH_PREPARATION_BYTES, bodies
            )
        return proposal.model_copy(update={"preparation": changed})

    rules = tuple(
        rule.model_copy(update={"proposal": compact(rule.proposal)}) for rule in policy.rules
    )
    default = compact(policy.default)
    if not bodies:
        return policy, ()
    return policy.model_copy(update={"rules": rules, "default": default}), tuple(bodies.values())


def _owner_prefix(operation: OperationRef) -> str:
    """Identities may hold any separator, so each one's length says where it ends."""
    parts = (operation.application_scope, operation.namespace_incarnation, operation.caller_key)
    identity = "".join(f"{len(part)}:{part}" for part in parts)
    return f"{sha256(identity.encode()).hexdigest()}:{operation.generation}/"


async def put_text(tx: _Repository, operation: OperationRef, body: str) -> int:
    """Store one text of this request; return the bytes it adds, none for a repeat."""
    ref = ExternalContentRef.of(body)
    owner_key = _owner_prefix(operation) + ref.sha256
    if await tx.get_text(owner_key) is not None:
        return 0
    await tx.put_text(
        ExternalContent(
            owner_kind=REQUEST_TEXT_KIND, owner_key=owner_key, session_id=None, body=body
        )
    )
    return ref.byte_length


async def read_text(
    tx: _Repository, operation: OperationRef, ref: ExternalContentRef, *, redactor: SecretRedactor
) -> str:
    """Return exactly the named text, or refuse. The caller has authorized the read."""
    try:
        body = ref.require(await tx.get_text(_owner_prefix(operation) + ref.sha256))
    except ExternalContentUnavailable:
        raise CollaborationUnavailable("Stored request text is missing or damaged.") from None
    if redactor.redact_text(body) != body:
        raise CollaborationContractError("Contract contains a workload secret.")
    return body


async def delete_texts(tx: _Repository, operation: OperationRef) -> int:
    """Delete every text of a request with its last record; return the bytes released."""
    return await tx.delete_texts(_owner_prefix(operation))
