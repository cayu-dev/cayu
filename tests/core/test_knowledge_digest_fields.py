"""A release that adds a field to a knowledge record leaves the stored digests as they are.

Publications, activations, proposed merges and more are held to digests over whole records,
and a later release takes them again from what it reads. A field that is left out of the
record while it has its default changes none of them; any other new field makes a repeated
write a conflict and a waiting merge impossible to decide.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import functools
import importlib
import inspect
import json
import pkgutil
import re
import subprocess
import sys
import typing
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field
from tests.core.test_knowledge_change_tools import _call, _tools
from tests.core.test_knowledge_change_tools import _keep as _keep_retirement
from tests.core.test_knowledge_flag_tool import _SEARCH, NAMESPACE, WINDOW, Script, _app, _session
from tests.core.test_knowledge_merge_review import _drop as _drop_merge
from tests.core.test_knowledge_merge_review import _keep as _keep_merge
from tests.core.test_knowledge_merge_review import _merge
from tests.core.test_knowledge_retirements import _PROPOSAL

import cayu.knowledge
import cayu.storage
from cayu._validation import canonical_durable_json_bytes
from cayu.knowledge.edits import propose_knowledge_edit
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceDisposition,
    KnowledgeEvidenceRole,
    KnowledgeStatus,
    KnowledgeVisibility,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.storage.migrations import SchemaMode

if typing.TYPE_CHECKING:
    from pydantic.fields import FieldInfo

#: The fields each of these models had when this was written down, with a "?" after one that
#: is left out while it has its default.
_RECORDED = Path(__file__).with_name("knowledge_digest_fields.json")

_HOW_TO_ADD = (
    "It would enter records and digests that are already stored. Give it a default that means 'not set' and "
    "leave it out while it has it, for example\n"
    "    {name}: str | None = Field(default=None, exclude_if=lambda value: value is None)\n"
    "A field that has to be required, or whose default says something, can't follow this. It "
    "breaks stored digests: repeated writes are refused and waiting proposals can't be decided. "
    "List that under Breaking changes, then record the field in " + _RECORDED.name + "."
)


def _models(annotation: Any) -> Iterator[type[BaseModel]]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    for part in typing.get_args(annotation):
        yield from _models(part)


def _writes_json(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and (
            node.func.attr == "model_dump_json"
            or (
                node.func.attr == "model_dump"
                and any(
                    keyword.arg == "mode" and ast.unparse(keyword.value) == "'json'"
                    for keyword in node.keywords
                )
            )
        )
    )


def _functions(node: ast.AST, owner: str = "") -> Iterator[tuple[ast.AST, str]]:
    """The functions and methods below ``node``, each with the name of its class."""

    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            yield child, owner
        else:
            yield from _functions(child, child.name if isinstance(child, ast.ClassDef) else owner)


def _models_named(dataclass: type) -> Iterator[type[BaseModel]]:
    """The models in the fields of ``dataclass`` and of the dataclasses it holds."""

    places = {**vars(sys.modules[dataclass.__module__]), **_every_model()}
    waiting, seen = [dataclass], set()
    while waiting:
        holder = waiting.pop()
        seen.add(holder)
        for field in dataclasses.fields(holder):
            for value in map(places.get, re.findall(r"\w+", str(field.type))):
                if not inspect.isclass(value):
                    continue
                if issubclass(value, BaseModel):
                    yield value
                elif dataclasses.is_dataclass(value) and value not in seen:
                    waiting.append(value)


@functools.cache
def _every_model() -> dict[str, type[BaseModel]]:
    """Every model of the package by name: a module may import one for type checking only."""

    found, waiting = {}, [BaseModel]
    while waiting:
        for model in waiting.pop().__subclasses__():
            waiting.append(model)
            if model.__module__.startswith("cayu."):
                found[model.__name__] = model
    return found


def _written_as_json() -> Iterator[type[BaseModel]]:
    """The knowledge models in every function that writes a model as JSON.

    What is stored or hashed is written that way, also inside other data. Which of a
    function's models it writes isn't told apart: they are the ones it names, the class it
    belongs to, what the functions it uses return, and what the dataclasses among those hold,
    another package's models too.

    Another package's model that such a function names itself is left out: a check's
    ``RunRequest`` is the only one, in the key that running checks are joined by, which no
    release after this one reads. What the function can't show isn't found either: a model it
    gets without a name for it, such as ``value: BaseModel`` (one function, which measures
    sizes), and one written some other way than by these two methods.
    """

    modules = [
        importlib.import_module(found.name)
        for package, about in ((cayu.knowledge, ""), (cayu.storage, "knowledge"))
        for found in pkgutil.walk_packages(package.__path__, f"{package.__name__}.")
        if about in found.name
    ]
    models = {
        name: value
        for module in modules
        for name, value in vars(module).items()
        if inspect.isclass(value)
        and issubclass(value, BaseModel)
        and value.__module__.startswith(("cayu.knowledge.", "cayu.storage."))
    }
    held = {
        name: set(_models_named(value))
        for module in modules
        for name, value in vars(module).items()
        if inspect.isclass(value) and dataclasses.is_dataclass(value)
    }
    for module in modules:
        for function, owner in _functions(ast.parse(inspect.getsource(module))):
            nodes = list(ast.walk(function))
            if not any(_writes_json(node) for node in nodes):
                continue
            names = {node.id for node in nodes if isinstance(node, ast.Name)} | {owner}
            names |= {node.attr for node in nodes if isinstance(node, ast.Attribute)}
            for used in [vars(module).get(name) for name in names]:
                if inspect.isfunction(used):
                    names.update(re.findall(r"\w+", str(used.__annotations__.get("return"))))
            yield from (models[name] for name in names & models.keys())
            for name in names & held.keys():
                yield from held[name]


def _digested() -> dict[str, type[BaseModel]]:
    """Those models and all that are nested in them, by class name."""

    found: dict[str, type[BaseModel]] = {}
    waiting = list(_written_as_json())
    while waiting:
        model = waiting.pop()
        if found.setdefault(model.__name__, model) is not model:
            raise AssertionError(f"Two stored models are called {model.__name__}.")
        for field in model.model_fields.values():
            if not field.exclude:
                waiting.extend(
                    nested
                    for nested in _models(field.annotation)
                    if found.get(nested.__name__) is not nested
                )
    return found


def _left_out_while_default(field: FieldInfo) -> bool:
    return (
        not field.is_required()
        and field.exclude_if is not None
        and bool(field.exclude_if(field.get_default(call_default_factory=True)))
    )


def _problems(model: type[BaseModel], recorded: list[str] | None) -> list[str]:
    """What about ``model`` changes a digest that a release before this one stored."""

    fields = {name: field for name, field in model.model_fields.items() if not field.exclude}
    if recorded is None:
        names = [f"{n}?" if _left_out_while_default(f) else n for n, f in fields.items()]
        return [
            f"{model.__name__} is stored or part of a digest and isn't in {_RECORDED.name}. "
            f"Add it, so that later fields are noticed: {json.dumps(names)}"
        ]
    known = {name.removesuffix("?"): name.endswith("?") for name in recorded}
    found = []
    for name in known.keys() - fields.keys():
        found.append(
            f"{model.__name__}.{name} is gone from the record. That breaks stored digests: list "
            f"it under Breaking changes, then take it out of {_RECORDED.name}."
        )
    for name, field in fields.items():
        left_out = _left_out_while_default(field)
        if name not in known and not left_out:
            found.append(f"{model.__name__}.{name} is new. {_HOW_TO_ADD.format(name=name)}")
        elif name in known and left_out is not known[name]:
            found.append(
                f"{model.__name__}.{name} is {'now' if left_out else 'no longer'} left out while "
                "it has its default. That breaks stored digests; put it back as it was."
            )
    return found


def test_a_field_added_to_a_digested_record_is_left_out_while_it_has_its_default() -> None:
    recorded = json.loads(_RECORDED.read_text(encoding="utf-8"))
    digested = _digested()
    # Nested, kept in an entry's metadata, built where it is hashed, a stored receipt, and
    # two held by dataclasses.
    assert {
        "KnowledgeEntry",
        "KnowledgeBasisItem",
        "KnowledgeRejectionDecision",
        "KnowledgeCorrection",
        "KnowledgeActivationReceipt",
        "AgentKnowledgeScope",
        "StructuredOutputSpec",
    } <= digested.keys()
    problems = [
        problem
        for name, model in sorted(digested.items())
        for problem in _problems(model, recorded.get(name))
    ]
    problems += [
        f"{name} is no longer stored or part of a digest; take it out of {_RECORDED.name}."
        for name in sorted(recorded.keys() - digested.keys())
    ]
    assert not problems, "\n\n".join(problems)


def test_the_check_names_the_field_and_what_to_write() -> None:
    class Nested(BaseModel):
        kind: str
        unset: str | None = Field(default=None, exclude_if=lambda value: value is None)
        wrong: int = Field(default=1, exclude_if=lambda value: value == 0)
        plain: str | None = None
        required: str
        kept_apart: str | None = Field(default=None, exclude=True)

    problems = _problems(Nested, ["kind"])
    assert [problem.split(" ")[0] for problem in problems] == [
        "Nested.wrong",
        "Nested.plain",
        "Nested.required",
    ]
    assert "plain: str | None = Field(default=None, exclude_if=" in problems[1]
    assert "Breaking changes" in problems[2]
    assert "gone" in _problems(Nested, ["kind", "unset?", "wrong", "plain", "required", "old"])[0]
    changed = _problems(Nested, ["kind?", "unset", "wrong", "plain", "required"])
    assert ["no longer" in changed[0], "now" in changed[1], len(changed)] == [True, True, 2]
    assert "isn't in" in _problems(Nested, None)[0]


_AT = datetime(2026, 3, 1, 12, tzinfo=UTC)
_DIGESTS: dict[str, tuple[BaseModel, str]] = {
    "entry, minimal": (
        KnowledgeEntry(id="n", text="T", created_at=_AT, updated_at=_AT),
        "be6492c127dcf395c845e686841c77bb6c8a5fad39445831ad9f239a0325d31b",
    ),
    "entry, full": (
        KnowledgeEntry(
            id="n",
            revision=2,
            text="T",
            namespace="space",
            labels={"team": "a"},
            kind="decision",
            visibility=KnowledgeVisibility.PROJECT,
            status=KnowledgeStatus.PENDING,
            created_by_type=KnowledgeActorType.USER,
            created_by="someone",
            created_at=_AT,
            updated_at=_AT,
            source_type="file",
            source_uri="file:///a.md",
            source_id="a.md",
            source_hash="h",
            aspects=["one"],
            impact_targets=["two"],
            importance=0.5,
            importance_source="person",
            confidence=0.25,
            last_used_at=_AT,
            expires_at=_AT,
            title="Title",
            metadata={"key": [1, None, "x"]},
            basis=[
                KnowledgeBasisItem(kind="file", reference="a.md", fingerprint="f", observed_at=_AT),
                KnowledgeBasisItem(kind="file", reference="b.md", observed_at=_AT),
            ],
            valid_until=_AT,
            last_confirmed_at=_AT,
        ),
        "eb6e3bf1580d9628daee2e1a07e4a9a8d3546d1edce90e4681f2fa353c4acc1d",
    ),
    "chunk, minimal": (
        KnowledgeChunk(id="c", entry_id="n", text="T", chunk_index=0),
        "baacde25d0e0df52178ea513e1738df79c5e64fd4719906d485dc97b08da1717",
    ),
    "evidence, minimal": (
        KnowledgeEvidence(
            id="e",
            entry_id="n",
            source_type="file",
            source_id="a.md",
            source_hash="h",
            created_at=_AT,
        ),
        "2695f77955b1abda6c4469d0489aa26699026c60c32c331a7d0cef1b1de8d84b",
    ),
    "evidence, full": (
        KnowledgeEvidence(
            id="e",
            entry_id="n",
            entry_revision=2,
            chunk_id="c",
            role=KnowledgeEvidenceRole.CONTRADICTING,
            source_type="file",
            source_id="a.md",
            source_uri="file:///a.md",
            source_revision="1",
            source_hash="h",
            locator={"line": 3},
            disposition=KnowledgeEvidenceDisposition.DETACHED,
            created_at=_AT,
            metadata={"key": "x"},
        ),
        "a90b36b6ebb62e2ac5f805d3313c68c5bafd886fb7a47d85b330d453b6adbbb4",
    ),
}


@pytest.mark.parametrize("name", _DIGESTS)
def test_a_record_keeps_the_digest_it_had(name: str) -> None:
    """A change here (a default, a name, how a value is written) breaks stored digests: list it
    under Breaking changes."""

    record, expected = _DIGESTS[name]
    document = canonical_durable_json_bytes(record.model_dump(mode="json"), "record")
    assert sha256(document).hexdigest() == expected


# Written by this code, decided by a release that has one more field on every record.

_NEXT_RELEASE = r"""
import importlib.machinery, re, sys

FIELD = sys.argv[1]
get_code = importlib.machinery.SourceFileLoader.get_code

def with_a_field(self, fullname):
    if fullname != "cayu.knowledge.records":
        return get_code(self, fullname)
    source = self.get_data(self.get_filename(fullname)).decode()
    for name in ("KnowledgeBasisItem", "KnowledgeEntry", "KnowledgeChunk", "KnowledgeEvidence"):
        source, made = re.subn(
            rf"(class {name}\(BaseModel\):.*?)(\n    @field_validator)",
            lambda found: found[1] + "    added_later: str | None = " + FIELD + "\n" + found[2],
            source, count=1, flags=re.S,
        )
        assert made == 1, name
    return compile(source, self.get_filename(fullname), "exec", dont_inherit=True)

importlib.machinery.SourceFileLoader.get_code = with_a_field
from tests.core.test_knowledge_digest_fields import _decide_what_waits
_decide_what_waits()
"""
_USUAL = "Field(default=None, exclude_if=lambda value: value is None)"
_ALL = KnowledgeAccessScope.privileged()
_WHO: dict[str, Any] = {"reviewer_identity": "person", "reviewer_version": "1"}


def _open(target: str) -> Any:
    if target.endswith(".sqlite"):
        return SQLiteKnowledgeStore(target)
    from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

    return PostgresKnowledgeStore(target, min_size=1, max_size=2, schema_mode=SchemaMode.CREATE)


def _note(entry_id: str, **changes: Any) -> KnowledgeEntry:
    basis = [KnowledgeBasisItem(kind="file", reference="a.md", observed_at=_AT)]
    return KnowledgeEntry(
        id=entry_id, text="Thirty days.", basis=basis, created_at=_AT, updated_at=_AT, **changes
    )


def _chunks(entry_id: str) -> list[KnowledgeChunk]:
    return [KnowledgeChunk(id=f"{entry_id}:0", entry_id=entry_id, text="Thirty.", chunk_index=0)]


async def _publish(store: Any) -> Any:
    evidence = KnowledgeEvidence(
        id="ev", entry_id="new", source_type="file", source_id="a", source_hash="h", created_at=_AT
    )
    return await store.publish_entry_revision(
        _note("new"), _chunks("new"), evidence=[evidence], access_scope=_ALL, operation_id="w-1"
    )


async def _review(store: Any, decision: str) -> Any:
    review = KnowledgeReviewWorkflow(store, access_scope=_ALL)
    if decision == "approve":
        return await review.approve("approve", operation_id="approve-1", **_WHO)
    decide = review.reject if decision == "reject" else review.archive_reviewed
    return await decide(decision, expected_revision=1, operation_id=f"{decision}-1", **_WHO)


_RETRIES: dict[str, Callable[[Any], Any]] = {
    "publish": _publish,
    "approve": lambda store: _review(store, "approve"),
    "reject": lambda store: _review(store, "reject"),
    "archive": lambda store: _review(store, "archive"),
}


class _Merge:
    """What the helpers read of a published merge, in another process."""

    def __init__(self, entry_id: str) -> None:
        self.replacement = SimpleNamespace(id=entry_id)


def _decide_what_waits() -> None:
    asked = json.loads(sys.stdin.read())

    async def decides() -> dict[str, str]:
        assert "added_later" in KnowledgeEntry.model_fields
        store, results = _open(asked["target"]), {}
        decisions: dict[str, Callable[[], Any]] = {
            **{name: lambda retry=retry: retry(store) for name, retry in _RETRIES.items()},
            "keep the edit": lambda: KnowledgeReviewWorkflow(store, access_scope=_ALL).keep(
                asked["ids"]["edit"], operation_id="keep-1", **_WHO
            ),
            "keep the retirement": lambda: _keep_retirement(store, _PROPOSAL),
            "keep the merge": lambda: _keep_merge(store, _Merge(asked["ids"]["kept"])),
            "drop the merge": lambda: _drop_merge(store, _Merge(asked["ids"]["dropped"])),
        }
        for name in asked["decisions"]:
            try:
                done = await decisions[name]()
            except Exception as error:
                results[name] = f"{type(error).__name__}: {error}"
            else:
                replayed = name in _RETRIES and getattr(done, "receipt", done).replayed
                results[name] = "replayed" if replayed else "done"
        await store.close()
        return results

    print("RESULT " + json.dumps(asyncio.run(decides())))


async def _next_release(field: str, **asked: Any) -> dict[str, str]:
    ran = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", _NEXT_RELEASE, field],
        input=json.dumps(asked),
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[2],
    )
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout.split("RESULT ")[-1])


@pytest.mark.anyio
@pytest.mark.store_semantics
async def test_what_waits_over_an_upgrade_that_adds_a_field_can_be_decided(tmp_path) -> None:
    from cayu.storage.notices_sqlite import SQLiteNoticeStore

    target = str(tmp_path / "knowledge.sqlite")
    store = _open(target)
    for decision in ("approve", "reject"):
        pending = _note(decision, status=KnowledgeStatus.PENDING)
        await store.create_entry(pending, _chunks(decision), access_scope=_ALL)
    for entry_id in ("archive", "edited"):
        await store.create_entry(_note(entry_id), _chunks(entry_id), access_scope=_ALL)
    for retry in _RETRIES.values():
        await retry(store)
    edit = await propose_knowledge_edit(
        store,
        await store.get_entry("edited", access_scope=_ALL),
        access_scope=_ALL,
        text="Ten days.",
        proposer="importer",
        reason="The file says ten.",
    )
    await store.create_entry(
        _note(WINDOW.entry_id, namespace=NAMESPACE, title="Returns window"),
        _chunks(WINDOW.entry_id),
        access_scope=_ALL,
    )
    script = Script()
    notices = SQLiteNoticeStore(target)
    app = _app(store, notices, script, _tools()["retire"], owned_resources=(notices,))
    try:
        _, made = await _session(app, script, "told", [_SEARCH, _call("retire")])
        assert made.structured["outcome"] == "proposed", made.content
    finally:
        await app.aclose()
    kept, dropped = await _merge(store, "kept"), await _merge(store, "dropped")
    ids = {
        "edit": edit.proposal_id,
        "kept": kept.replacement.id,
        "dropped": dropped.replacement.id,
    }
    await store.close()

    # A plain field is what the check above refuses: nothing that reads a digest works.
    waiting = ["keep the merge", "drop the merge"]
    plain = await _next_release("None", target=target, ids=ids, decisions=[*_RETRIES, *waiting])
    assert all("conflicts with" in result for result in plain.values()), plain

    decisions = [*_RETRIES, "keep the edit", "keep the retirement", *waiting]
    usual = await _next_release(_USUAL, target=target, ids=ids, decisions=decisions)
    assert usual == {name: "replayed" if name in _RETRIES else "done" for name in decisions}


@pytest.mark.anyio
@pytest.mark.store_semantics
async def test_a_merge_that_waits_over_the_upgrade_in_postgres(postgres_test_dsn) -> None:
    store = _open(postgres_test_dsn)
    ids = {"kept": (await _merge(store)).replacement.id}
    await store.close()
    asked = {"target": postgres_test_dsn, "ids": ids, "decisions": ["keep the merge"]}
    assert await _next_release(_USUAL, **asked) == {"keep the merge": "done"}
