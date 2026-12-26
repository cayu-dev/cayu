"""Values are passed on as checked within one operation; boundaries still check all."""

import json

import pytest
from pydantic import StrictInt, StrictStr, model_validator
from tests.core.producer_export_scenario import completed_export_scenario

from cayu.collaboration import InMemoryCollaborationStore, _preparation, prepared_admission
from cayu.collaboration._contracts import (
    MAX_DEPTH,
    MAX_NODES,
    CollaborationConflict,
    CollaborationContractError,
    ContractValue,
    ObjectRef,
    OwnerRef,
)
from cayu.collaboration._preparation import (
    checked_contract_bytes,
    contract_bytes,
    prepare_contract,
    require_checked_contract,
    require_exact_contract,
)
from cayu.collaboration._producer_store import completion_operation, read_output_registration
from cayu.collaboration._request_store import operation_key
from cayu.collaboration._transaction_reads import find_record, read_record
from cayu.collaboration.participants import CollaborationUnavailable
from cayu.collaboration.peer_content import PeerContentReference
from cayu.sessions.memory import InMemorySessionStore
from cayu.vaults.redaction import SecretRedactor

REDACTOR = SecretRedactor()
SECRET = "workload-secret-value"


class Leaf(ContractValue):
    text: StrictStr
    size: StrictInt

    @model_validator(mode="after")
    def coherent(self):
        if self.size != len(self.text):
            raise ValueError("Size conflicts with its text.")
        return self


class Tree(ContractValue):
    leaf: Leaf


class OtherTree(ContractValue):
    leaf: Leaf


def tree(text="one", size=None):
    return Tree(leaf=Leaf(text=text, size=len(text) if size is None else size))


def changed(value, text):
    """Change a frozen value in place, as only code around the contract could."""
    object.__setattr__(value.leaf, "text", text)
    return value


def refusal(call):
    try:
        call()
    except Exception as error:
        return type(error), str(error)
    return None


@pytest.mark.parametrize(
    ("expected", "kind"),
    [
        (lambda: tree(), None),
        (lambda: tree("two"), CollaborationConflict),
        (lambda: OtherTree(leaf=Leaf(text="one", size=3)), CollaborationConflict),
        (lambda: changed(tree(), "other"), CollaborationContractError),
        (lambda: changed(tree(), ["one"]), CollaborationContractError),
        (lambda: changed(tree(), "\ud800"), CollaborationContractError),
        (lambda: tree(SECRET), CollaborationContractError),
    ],
    ids=["same", "different", "schema", "invalid", "type", "surrogate", "secret"],
)
def test_a_comparison_with_a_checked_value_refuses_like_the_full_one(expected, kind):
    redactor = SecretRedactor(SECRET)
    checked = prepare_contract(Tree, tree(), redactor=redactor)
    found = refusal(lambda: require_checked_contract(expected(), checked, redactor=redactor))
    assert found == refusal(lambda: require_exact_contract(expected(), checked, redactor=redactor))
    assert (None if found is None else found[0]) is kind
    if kind is not None:
        assert SECRET not in found[1]


def test_equal_content_that_nobody_checked_is_still_prepared():
    for text, redactor in ((SECRET, SecretRedactor(SECRET)), ("one", REDACTOR)):
        left, right = tree(text), tree(text)
        if text != SECRET:
            changed(left, "invalid"), changed(right, "invalid")
        with pytest.raises(CollaborationContractError):
            require_exact_contract(left, right, redactor=redactor)


def test_a_float_does_not_pass_for_the_integer_it_is_written_as():
    owner = OwnerRef(application_scope="scope", owner_id="owner", incarnation="one")
    exact = ObjectRef(owner=owner, kind="resolver", object_id="id", incarnation="one", revision=1)
    loose = exact.model_copy(update={"revision": 1.0})
    checked = prepare_contract(ObjectRef, exact, redactor=REDACTOR)
    for compare, left, right in (
        (require_exact_contract, exact, loose),
        (require_exact_contract, loose, exact),
        (require_checked_contract, loose, checked),
    ):
        with pytest.raises(CollaborationContractError):
            compare(left, right, redactor=REDACTOR)


def test_a_checked_value_changed_afterwards_never_yields_its_old_bytes():
    checked = prepare_contract(Tree, tree(), redactor=REDACTOR)
    original = checked_contract_bytes(checked)
    assert original == contract_bytes(checked, redactor=REDACTOR)
    changed(checked, "other")
    assert checked_contract_bytes(checked) != original
    with pytest.raises(CollaborationContractError):
        require_checked_contract(tree(), checked, redactor=REDACTOR)
    with pytest.raises(CollaborationContractError):
        checked_contract_bytes({"leaf": {}})


KEY = ("namespace", 1, "key")


@pytest.mark.anyio
async def test_a_row_is_checked_once_per_transaction_and_again_in_the_next(monkeypatch):
    store = InMemoryCollaborationStore()
    prepared = []
    prepare = _preparation._prepare_contract

    def counted(schema, value, *, redactor):
        prepared.append(schema)
        return prepare(schema, value, redactor=redactor)

    monkeypatch.setattr("cayu.collaboration._transaction_reads._prepare_contract", counted)

    async def read(tx, redactor=REDACTOR, schema=Tree):
        return await read_record(tx, schema, "operations", KEY, redactor=redactor)

    async with store._transaction("scope", write=True) as tx:
        assert await find_record(tx, Tree, "operations", KEY, redactor=REDACTOR) is None
        with pytest.raises(CollaborationContractError):
            await read(tx)
        await tx.put("operations", KEY, tree(SECRET), insert=True)
        first = await read(tx)
        assert await read(tx) is first and prepared == [Tree]
        # Another schema or other secrets need their own check.
        assert type(await read(tx, schema=OtherTree)) is OtherTree
        with pytest.raises(CollaborationContractError):
            await read(tx, SecretRedactor(SECRET))
        assert len(prepared) == 3
        # A value changed between two steps is read from its row again.
        changed(first, "other")
        again = await read(tx)
        assert again is not first and again.leaf.text == SECRET and len(prepared) == 4
        # The transaction's own writes replace what it read.
        await tx.put("operations", KEY, tree("two"), insert=False)
        assert (await read(tx)).leaf.text == "two" and len(prepared) == 5
        await tx.delete("operations", KEY)
        assert await find_record(tx, Tree, "operations", KEY, redactor=REDACTOR) is None
        await tx.put("operations", KEY, tree("two"), insert=True)
        await read(tx)
    async with store._transaction("scope", write=False) as tx:
        count = len(prepared)
        assert (await read(tx)).leaf.text == "two" and len(prepared) == count + 1
    store._scopes["scope"]["operations", KEY]["leaf"]["text"] = "corrupt"
    async with store._transaction("scope", write=False) as tx:
        for _ in range(2):
            with pytest.raises(CollaborationContractError):
                await read(tx)
    await store.close()


@pytest.mark.anyio
async def test_memory_transactions_stay_isolated_without_a_deep_copy():
    store = InMemoryCollaborationStore()
    async with store._transaction("scope", write=True) as tx:
        await tx.put("operations", KEY, tree(), insert=True)
        (await tx.get("operations", KEY))["leaf"]["text"] = "changed by a reader"
    with pytest.raises(ConnectionError):
        async with store._transaction("scope", write=True) as tx:
            await tx.put("operations", KEY, tree("two"), insert=False)
            await tx.put("operations", ("namespace", 1, "new"), tree(), insert=True)
            raise ConnectionError
    async with store._transaction("scope", write=False) as tx:
        await tx.delete("operations", KEY)
    async with store._transaction("scope", write=False) as tx:
        assert await tx.get("operations", KEY) == {"leaf": {"text": "one", "size": 3}}
        assert await tx.get("operations", ("namespace", 1, "new")) is None
    await store.close()


def nested(depth):
    return '{"a":' * depth + "1" + "}" * depth


DOCUMENTS = {
    "plain": '{"a":[1,true,null,"x"],"b":{"c":-5}}',
    "escaped": json.dumps({"a": 'line\n"quoted"\\ \x01'}, separators=(",", ":")),
    "unicode": '{"a":"\u00e9\u4e2d\U0001f600"}',
    "escaped-unicode": '{"a":"\\u00e9"}',
    "key-order": '{"b":1,"a":2}',
    "spaces": '{"a": 1}',
    "duplicate": '{"a":1,"a":1}',
    "fraction": '{"a":0.5}',
    "integral-float": '{"a":1.0}',
    "small-float": '{"a":1e-07}',
    "nan": '{"a":NaN}',
    "nul": '{"a":"\\u0000"}',
    "text-like-nul": '{"a":"\\\\u0000"}',
    "surrogate": '{"a":"\\ud800"}',
    "raw-surrogate": '{"a":"\ud800"}',
    "largest-integer": json.dumps({"a": 2**63 - 1}, separators=(",", ":")),
    "integer-too-large": json.dumps({"a": 2**63}, separators=(",", ":")),
    "huge-integer": '{"a":1' + "0" * 200 + "}",
    "deepest": nested(MAX_DEPTH),
    "too-deep": nested(MAX_DEPTH + 1),
    "far-too-deep": nested(5_000),
    "most-nodes": json.dumps({"a": [1] * (MAX_NODES - 2)}, separators=(",", ":")),
    "too-many-nodes": json.dumps({"a": [1] * MAX_NODES}, separators=(",", ":")),
    "too-large": '{"a":"' + "x" * 64_000 + '"}',
    "not-an-object": "[1]",
    "not-json": "{",
}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_embedded_documents_are_accepted_exactly_as_by_the_bounded_walk(name, monkeypatch):
    def decode():
        try:
            return prepared_admission._snapshot_document(DOCUMENTS[name], max_bytes=64_000)
        except CollaborationContractError as error:
            return str(error)

    found = decode()
    # Without the proof, the bounded walk alone decides.
    monkeypatch.setattr(prepared_admission, "_is_canonical_document", lambda *_: False)
    assert found == decode()


def test_a_changed_document_is_not_the_text_it_was_validated_from():
    same = prepared_admission._is_canonical_text
    assert same({"a": 1}, '{"a":1}', "document", 100)
    assert same({"a": 1.0}, '{"a":1}', "document", 100)  # Only the walk spells floats.
    assert not same({"a": 2}, '{"a":1}', "document", 100)
    with pytest.raises(ValueError):
        same({"a": object()}, '{"a":1}', "document", 100)


@pytest.fixture
async def answered(monkeypatch):
    """One retained producer answer in the in-memory stores, before its publication."""
    stores = (InMemoryCollaborationStore(), InMemorySessionStore())
    values, context = await completed_export_scenario(
        (*stores, lambda: stores[0], ("memory", None)), monkeypatch
    )
    yield stores[0], values, context
    await stores[0].close()


@pytest.mark.anyio
async def test_a_corrupt_completion_is_refused_by_every_later_transaction(answered):
    store, values, _context = answered
    app, proposal = values[0], values[6]
    redactor = app._secret_redactor
    scope = proposal.operation.application_scope
    key = operation_key(completion_operation(proposal, redactor))

    async def read():
        async with store._transaction(scope, write=False) as tx:
            await read_output_registration(tx, proposal, redactor=redactor)
            return await read_output_registration(tx, proposal, redactor=redactor)

    assert (await read()).command == proposal
    stored = store._scopes[scope]["operations", key]
    original = stored["native_commitment"]
    stored["native_commitment"] = "sha256:" + "0" * 64
    with pytest.raises(CollaborationUnavailable, match="completion representations conflict"):
        await read()
    stored["native_commitment"] = original
    assert (await read()).command == proposal
    source = stored["output"]["registration"]["operation"]
    source["caller_key"] += "-other"
    with pytest.raises(CollaborationConflict):
        await read()


@pytest.mark.anyio
async def test_one_answer_prepares_a_bounded_number_of_contracts(answered, monkeypatch):
    """Direct owner calls, so the number doesn't depend on how often a host passes."""
    _store, values, context = answered
    app, proposal = values[0], values[6]
    destination = proposal.destinations[0]
    prepared = []
    prepare = _preparation._prepare_contract

    def counted(schema, value, *, redactor):
        prepared.append(schema)
        return prepare(schema, value, redactor=redactor)

    exported = await app.export_producer_output(proposal, destination.operation, context=context)
    source = await app.lookup_session_export(exported.request, context=context)
    policy = app._session_export_coordinator.registration.policy
    policy.register_export(
        source.receipt,
        payload_sha256=PeerContentReference.of("retained answer").content_sha256,
        consumer_id=destination.recipient.participant_id,
    )
    policy.allowed_receipts.add(proposal.operation.caller_key)
    monkeypatch.setattr(_preparation, "_prepare_contract", counted)
    monkeypatch.setattr("cayu.collaboration._transaction_reads._prepare_contract", counted)
    await app.publish_producer_outcome(proposal, destination=destination.operation, context=context)
    delivered = await app.deliver_producer_output(proposal, destination.operation, context=context)
    assert delivered.receipt is not None and delivered.receipt.status == "appended"
    # 623 with one read per row and transaction, and 1,298 without. The room is for new
    # fields and records, not for checking a value again that this operation checked.
    assert 0 < len(prepared) <= 700
