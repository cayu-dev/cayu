"""The ready-made upkeep: ``knowledge_upkeep``, its prompt part and the count."""

from __future__ import annotations

import asyncio
import collections
import contextvars
import inspect
import json
from datetime import UTC, datetime, timedelta

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.cli import main
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.knowledge import upkeep
from cayu.knowledge.at_use import (
    KNOWLEDGE_UNCHECKED_LINE,
    knowledge_flags_scope,
    knowledge_use_notes,
)
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECKS_PER_USE,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_checks_scope,
    valid_until_check,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeRevisionRef, KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery, KnowledgeListResult
from cayu.knowledge.upkeep import (
    KNOWLEDGE_UPKEEP_PROMPT,
    KnowledgeUpkeepCounts,
    count_knowledge_upkeep,
    knowledge_upkeep,
)
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelStreamEvent
from cayu.sessions.requests import ResumeRequest
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeEntry,
    SQLiteKnowledgeStore,
    SQLiteSessionStore,
)
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.notices_sqlite import SQLiteNoticeStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool
from cayu.tools.user_input import UserInputTool

_SCOPE = KnowledgeAccessScope.privileged()
_NOW = datetime.now(UTC)
_MARK = "May be out of date: Its valid-until date has passed"
_BASIS = [KnowledgeBasisItem(kind="file", reference="rates.csv", observed_at=_NOW)]


def _stores(backend: str, tmp_path):
    if backend == "memory":
        return InMemoryKnowledgeStore(access_scope=_SCOPE), InMemoryNoticeStore()
    path = tmp_path / "cayu.sqlite"
    return SQLiteKnowledgeStore(path, access_scope=_SCOPE), SQLiteNoticeStore(str(path))


async def _seed(store) -> None:
    for entry_id, until in (
        ("undated", None),
        ("current", _NOW + timedelta(days=9)),
        ("expired", _NOW - timedelta(days=9)),
    ):
        await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id=entry_id, text=f"The {entry_id} rate is 5.", valid_until=until
            )
        )


async def _close(*stores) -> None:
    for store in stores:
        close = getattr(store, "close", None)
        if close is not None:
            await close()


async def _read(app: CayuApp, store, notices, entry_id: str) -> str:
    binding = KnowledgeCheckBinding(app.knowledge_checks, notices=notices)
    with knowledge_flags_scope(notices), knowledge_checks_scope(binding):
        result = await ReadKnowledgeTool().run(
            ToolContext(session_id="s", knowledge_store=store), {"entry_id": entry_id}
        )
    return result.content


async def _show(app: CayuApp, store, notices, entry_id: str) -> None:
    """Gather the notes on an entry of any status, as every reader does before showing it."""

    entry = await store.get_entry(entry_id)
    await knowledge_use_notes(
        [KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)],
        flags=notices,
        knowledge=store,
        session_id="s",
        checks=KnowledgeCheckBinding(app.knowledge_checks, notices=notices),
    )


def _own_check() -> KnowledgeCheck:
    async def run(subject):
        return KnowledgeCheckVerdict.still_correct()

    return KnowledgeCheck(id="own", reasons=frozenset({"own_reason"}), run=run)


def _says(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _system_text(request) -> str:
    return "\n".join(
        part.text
        for message in request.messages
        if message.role == "system"
        for part in message.content
    )


# --- What the call registers ----------------------------------------------------------


def test_nothing_is_registered_without_the_call() -> None:
    app = CayuApp(enable_logging=False)
    assert app.knowledge_checks.checks == ()


def test_the_call_adds_the_date_check_after_the_apps_own_checks() -> None:
    app = CayuApp(enable_logging=False, knowledge_checks=KnowledgeChecks([_own_check()]))
    assert knowledge_upkeep(app) is None
    assert [check.id for check in app.knowledge_checks.checks] == ["own", "cayu.valid-until"]
    owner = app.knowledge_checks.check_for_reason("valid_until_passed")
    assert owner is not None and owner.id == "cayu.valid-until"


@pytest.mark.parametrize(
    ("first", "message"),
    [
        (knowledge_upkeep, "'cayu.valid-until' is already registered"),
        (
            lambda app: app.knowledge_checks.register(valid_until_check()),
            "'cayu.valid-until' is already registered",
        ),
        (
            lambda app: app.knowledge_checks.register(valid_until_check(id="own-date-check")),
            "'valid_until_passed' belongs to both 'own-date-check'",
        ),
    ],
    ids=["called-twice", "registered-by-hand", "registered-under-another-id"],
)
def test_a_second_date_check_is_refused_and_the_error_names_the_call(first, message) -> None:
    app = CayuApp(enable_logging=False)
    first(app)
    before = app.knowledge_checks.checks
    with pytest.raises(ValueError, match=message) as refused:
        knowledge_upkeep(app)
    assert any("call it once" in note for note in refused.value.__notes__)
    assert app.knowledge_checks.checks == before


def test_apps_that_share_their_checks_share_the_call() -> None:
    checks = KnowledgeChecks()
    first, second = (CayuApp(enable_logging=False, knowledge_checks=checks) for _ in range(2))
    knowledge_upkeep(first)
    with pytest.raises(ValueError) as refused:
        knowledge_upkeep(second)
    assert any("which apps may share" in note for note in refused.value.__notes__)
    assert [check.id for check in second.knowledge_checks.checks] == ["cayu.valid-until"]


def test_the_prompt_is_the_text_that_was_measured() -> None:
    """What models record with this wording was measured, so another word is another text:
    measure again before changing it here."""

    assert KNOWLEDGE_UPKEEP_PROMPT == (
        "When you remember something, also record where it comes from and how long it holds. "
        "`basis`: the file, record or document you checked it against; leave it out if you "
        "checked none. If the user names a source you haven't read, name it in the text, not "
        "in `basis`. `valid_until`: set it whenever the fact has an end, stated or implied "
        "(such as `for the rest of the month`). Call current_time first to work out the full "
        "date, and use the end of that day if no time is given. If you can't work out an "
        "end, leave it out. Never invent a source or an end."
    )


def test_the_call_registers_no_tool_and_needs_none() -> None:
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="a", model="m", system_prompt=KNOWLEDGE_UPKEEP_PROMPT))
    knowledge_upkeep(app)
    assert not app._agent_registry.registrations["a"].tools


def test_the_prompt_text_survives_being_written_into_generated_code() -> None:
    """Generated projects hold the text inside string literals, some of them triple-quoted.
    A backslash, triple quotes or a character past the basic plane would come out changed
    there, or fail the generation."""

    assert "\\" not in KNOWLEDGE_UPKEEP_PROMPT
    assert '"""' not in KNOWLEDGE_UPKEEP_PROMPT and "'''" not in KNOWLEDGE_UPKEEP_PROMPT
    assert max(map(ord, KNOWLEDGE_UPKEEP_PROMPT)) <= 0xFFFF


# --- What a read shows and costs ------------------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_only_an_entry_past_its_date_reads_differently(backend, tmp_path) -> None:
    async def run():
        store, notices = _stores(backend, tmp_path)
        await _seed(store)
        plain, kept = CayuApp(enable_logging=False), CayuApp(enable_logging=False)
        knowledge_upkeep(kept)
        try:
            shown = {
                entry_id: (
                    await _read(plain, store, notices, entry_id),
                    await _read(kept, store, notices, entry_id),
                )
                for entry_id in ("undated", "current", "expired")
            }
            unkept = await _read(kept, store, None, "expired")
            return shown, unkept, await list_knowledge_flags(notices)
        finally:
            await _close(store)

    shown, unkept, flags = asyncio.run(run())
    assert shown["undated"][0] == shown["undated"][1]
    assert shown["current"][0] == shown["current"][1]
    before, after = shown["expired"]
    assert _MARK not in before and "The expired rate is 5." in before
    assert _MARK in after and "The expired rate is 5." in after
    # A person's flag needs a notice store; the model's mark doesn't.
    assert _MARK in unkept
    assert [(flag.ref.entry_id, flag.reason) for flag in flags] == [
        ("expired", "valid_until_passed")
    ]


def test_an_edit_keeps_the_date_and_a_confirmation_clears_the_flag(tmp_path, capsys) -> None:
    path = str(tmp_path / "cayu.sqlite")

    def read() -> bool:
        async def run():
            store, notices = _stores("sqlite", tmp_path)
            app = CayuApp(enable_logging=False)
            knowledge_upkeep(app)
            try:
                return await _read(app, store, notices, "expired")
            finally:
                await _close(store, notices)

        return _MARK in asyncio.run(run())

    def cli(*arguments: str) -> dict:
        capsys.readouterr()
        assert main(["knowledge", *arguments, "--sqlite", path]) == 0
        return json.loads(capsys.readouterr().out)

    def listed() -> list[int]:
        return [flag["revision"] for flag in cli("flags", "list", "--json")["flags"]]

    async def seed():
        store, notices = _stores("sqlite", tmp_path)
        await _seed(store)
        await _close(store, notices)

    asyncio.run(seed())
    assert read() and listed() == [1]
    # The old revision's flag is settled, but the new one has the same date.
    cli("edit", "expired", "The expired rate is 6.", "--revision", "1")
    assert listed() == []
    assert read() and listed() == [2]
    cli("confirm", "expired", "--revision", "2")
    assert listed() == []
    assert not read() and listed() == []
    # Confirming at once, before a read has flagged the new revision, doesn't stop the flag.
    cli("edit", "expired", "The expired rate is 7.", "--revision", "2")
    cli("confirm", "expired", "--revision", "3")
    assert listed() == []
    assert read() and listed() == [3]
    cli("confirm", "expired", "--revision", "3")
    assert not read() and listed() == []


def test_a_new_date_takes_a_replacement_with_other_text(tmp_path, capsys, monkeypatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from cayu.cli import _control_plane_actions
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.server import ServerConfig, create_server

    store, notices = _stores("sqlite", tmp_path)
    app = CayuApp(
        enable_logging=False,
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
        notice_store=notices,
    )

    def cli(*arguments: str) -> tuple[int, dict]:
        capsys.readouterr()
        code = main(["knowledge", *arguments])
        return code, json.loads(capsys.readouterr().out)

    def add(text: str, until: str) -> tuple[int, dict]:
        return cli("add", text, "--valid-until", until)

    old, new = "2020-01-01T00:00:00Z", "2099-01-01T00:00:00Z"
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        code, added = add("The rate is 5.", old)
        assert code == 0
        entry_id = added["result"]["entry_id"]
        # Only the date differs: refused while the entry is kept, and once it is archived.
        code, refused = add("The rate is 5.", new)
        assert code == 1 and refused["error"]["status_code"] == 409
        code, replaced = add("The rate is 5, checked again.", new)
        assert code == 0 and replaced["result"]["entry_id"] != entry_id
        assert cli("archive", entry_id, "--reason", "Its date has passed.")[0] == 0
        code, refused = add("The rate is 5.", new)
        assert code == 1 and refused["error"]["status_code"] == 409
        assert entry_id in refused["error"]["message"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_read_costs_a_few_more_store_reads_dated_or_not(backend, tmp_path) -> None:
    """The costs the guide states, counting every call to either store."""

    async def run():
        store, notices = _stores(backend, tmp_path)
        await _seed(store)
        for status in (KnowledgeStatus.PENDING, KnowledgeStatus.ARCHIVED):
            await store.create_entry(
                KnowledgeEntry(
                    id=status.value,
                    text="A fact.",
                    status=status,
                    valid_until=_NOW - timedelta(days=9),
                )
            )
        calls: collections.Counter[str] = collections.Counter()
        inside: contextvars.ContextVar[bool] = contextvars.ContextVar("inside", default=False)

        def count(target, name):
            method = getattr(target, name)

            async def counted(*args, **kwargs):
                if inside.get():  # A store's call to itself.
                    return await method(*args, **kwargs)
                calls[name] += 1
                token = inside.set(True)
                try:
                    return await method(*args, **kwargs)
                finally:
                    inside.reset(token)

            setattr(target, name, counted)

        for target in (store, notices):
            for name, _ in inspect.getmembers(type(target), inspect.iscoroutinefunction):
                if not name.startswith("_") and name != "close":
                    count(target, name)
        plain, kept = CayuApp(enable_logging=False), CayuApp(enable_logging=False)
        knowledge_upkeep(kept)

        async def extra(entry_id: str) -> dict[str, int]:
            spent = []
            for app in (plain, kept):
                calls.clear()
                await _show(app, store, notices, entry_id)
                spent.append(calls.copy())
            assert not spent[0] - spent[1]
            return dict(spent[1] - spent[0])

        try:
            names = ("undated", "current", "expired", "expired again", "pending", "archived")
            return {name: await extra(name.split()[0]) for name in names}
        finally:
            await _close(store)

    costs = asyncio.run(run())
    three = {"get_entry": 1, "read_confirmation": 1, "read_check_renewals": 1}
    assert costs["undated"] == costs["current"] == three
    again = costs["expired again"]
    assert sum(again.values()) == 4 and three.items() <= (again | {"get_entry": 1}).items()
    # The first flag also looks up which store it is about and whether it stands already.
    assert collections.Counter(costs["expired"]) - collections.Counter(again) == {
        "read_store_identity": 1,
        "get_notice": 1,
        "raise_notice": 1,
    }
    assert costs["pending"] == costs["archived"] == {"get_entry": 1}


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_store_too_slow_to_check_marks_entries_without_a_date_too(backend, tmp_path) -> None:
    async def run():
        store, notices = _stores(backend, tmp_path)
        await _seed(store)
        app = CayuApp(enable_logging=False, knowledge_checks=KnowledgeChecks(deadline_seconds=0.2))
        knowledge_upkeep(app)
        read = store.read_check_renewals

        async def slow(*args, **kwargs):
            await asyncio.sleep(5)
            return await read(*args, **kwargs)

        store.read_check_renewals = slow
        try:
            return await _read(app, store, notices, "undated")
        finally:
            await _close(store)

    shown = asyncio.run(run())
    assert KNOWLEDGE_UNCHECKED_LINE in shown
    assert "The undated rate is 5." in shown


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_a_result_past_the_checks_bound_leaves_the_rest_not_checked(backend, tmp_path) -> None:
    async def run():
        store, notices = _stores(backend, tmp_path)
        refs = []
        for index in range(MAX_KNOWLEDGE_CHECKS_PER_USE + 2):
            entry = await store.create_entry(KnowledgeEntry(id=f"e{index}", text="A fact."))
            refs.append(KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision))
        app = CayuApp(enable_logging=False, knowledge_checks=KnowledgeChecks(deadline_seconds=30))
        knowledge_upkeep(app)
        try:
            notes = await knowledge_use_notes(
                refs,
                flags=notices,
                knowledge=store,
                session_id="s",
                checks=KnowledgeCheckBinding(app.knowledge_checks, notices=notices),
            )
            return refs, notes.unchecked
        finally:
            await _close(store)

    refs, unchecked = asyncio.run(run())
    assert unchecked == frozenset(refs[MAX_KNOWLEDGE_CHECKS_PER_USE:])


# --- In an app that runs an agent -----------------------------------------------------


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_an_agent_is_told_and_a_person_finds_the_flag_with_no_extra_model_run(
    backend, tmp_path
) -> None:
    async def run(kept: bool):
        folder = tmp_path / str(kept)
        folder.mkdir()
        store, notices = _stores(backend, folder)
        await _seed(store)
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="c1", name="read_knowledge", arguments={"entry_id": "expired"}
                    ),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ],
                _says("done"),
            ]
        )
        app = CayuApp(enable_logging=False, knowledge_store=store, notice_store=notices)
        prompt = "Answer briefly."
        if kept:
            knowledge_upkeep(app)
            prompt = f"{prompt}\n{KNOWLEDGE_UPKEEP_PROMPT}"
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
        )
        app.register_agent(
            AgentSpec(name="a", model="m", system_prompt=prompt), tools=[ReadKnowledgeTool()]
        )
        try:
            async for _ in app.run(
                RunRequest(agent_name="a", messages=[Message.text("user", "?")])
            ):
                pass
            return provider.requests, await list_knowledge_flags(notices)
        finally:
            await app.aclose()
            await _close(store)

    requests, flags = asyncio.run(run(True))
    assert len(requests) == 2
    assert KNOWLEDGE_UPKEEP_PROMPT in _system_text(requests[0])
    assert _MARK in requests[1].model_dump_json()
    assert [flag.ref.entry_id for flag in flags] == ["expired"]

    requests, flags = asyncio.run(run(False))
    assert len(requests) == 2 and flags == []
    assert _system_text(requests[0]) == "Answer briefly."
    assert _MARK not in requests[1].model_dump_json()


@pytest.mark.parametrize("paused", [False, True], ids=["between-turns", "waiting-for-an-answer"])
def test_a_running_session_keeps_its_prompt_and_a_new_one_gets_the_new_prompt(
    tmp_path, paused
) -> None:
    ask = [Message.text("user", "?")]
    asks = [
        ModelStreamEvent.tool_call(id="q1", name="ask_user", arguments={"question": "Which?"}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]

    async def turns(kept: bool, script, steps):
        """What a process that builds the app this way sends the model for ``steps``."""

        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        provider = ScriptedModelProvider(script)
        app = CayuApp(enable_logging=False, session_store=store)
        prompt = "Answer briefly."
        if kept:
            knowledge_upkeep(app)
            prompt = f"{prompt}\n{KNOWLEDGE_UPKEEP_PROMPT}"
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="a", model="m", system_prompt=prompt), tools=[UserInputTool()]
        )
        events = []
        try:
            for step in steps:
                events += [event async for event in step(app)]
            return [_system_text(request) for request in provider.requests], events
        finally:
            await app.aclose()
            await _close(store)

    def start(session_id):
        return lambda app: app.run(RunRequest(agent_name="a", session_id=session_id, messages=ask))

    async def run():
        first, events = await turns(False, [asks if paused else _says("ok")], [start("old")])
        if paused:
            waiting = next(e for e in events if e.type is EventType.SESSION_AWAITING_USER_INPUT)
            answer = UserInputResponse(
                session_id="old", input_id=waiting.payload["input_id"], answer="yes"
            )

        def goes_on(app):
            if paused:
                return app.resolve_user_input(answer)
            return app.resume(ResumeRequest(session_id="old", messages=ask))

        later, _ = await turns(True, [_says("ok"), _says("ok")], [goes_on, start("new")])
        return first, later

    first, (continued, fresh) = asyncio.run(run())
    assert first == [continued] == ["Answer briefly."]
    assert fresh == f"Answer briefly.\n{KNOWLEDGE_UPKEEP_PROMPT}"


# --- The count ------------------------------------------------------------------------


@pytest.mark.store_semantics
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_the_count_tells_what_entries_record(backend, tmp_path, request, monkeypatch) -> None:
    monkeypatch.setattr(upkeep, "_PAGE_ENTRIES", 2)
    past, future = _NOW - timedelta(days=1), _NOW + timedelta(days=1)
    active, pending = KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING

    def entries():
        for index, (status, basis, until) in enumerate(
            [
                (active, [], None),
                (active, _BASIS, None),
                (active, [], past),
                (active, _BASIS, _NOW),
                (active, _BASIS, future),
                (pending, _BASIS, past),
                (pending, [], None),
                (KnowledgeStatus.ARCHIVED, _BASIS, past),
            ]
        ):
            yield KnowledgeEntry(
                id=f"e{index}",
                namespace="team",
                text="A fact.",
                status=status,
                basis=basis,
                valid_until=until,
            )
        yield KnowledgeEntry(id="other", namespace="elsewhere", text="A fact.")

    async def run():
        if backend == "postgres":
            from cayu.storage import migrations as schema
            from cayu.storage.knowledge_postgres import PostgresKnowledgeStore

            store = PostgresKnowledgeStore(
                request.getfixturevalue("postgres_test_dsn"),
                min_size=1,
                max_size=2,
                schema_mode=schema.SchemaMode.CREATE,
                access_scope=_SCOPE,
            )
        else:
            store, _ = _stores(backend, tmp_path)
        try:
            empty = await count_knowledge_upkeep(store)
            for entry in entries():
                await store.create_entry(entry)
            before = await store.newest_change_sequence()
            team = await count_knowledge_upkeep(store, namespace="team", now=_NOW)
            everywhere = await count_knowledge_upkeep(store, now=_NOW)
            assert await store.newest_change_sequence() == before
            return empty, team, everywhere
        finally:
            await _close(store)

    empty, team, everywhere = asyncio.run(run())
    assert empty.active == empty.pending == KnowledgeUpkeepCounts()
    assert team.active == KnowledgeUpkeepCounts(
        total=5, with_basis=3, with_valid_until=3, with_both=2, with_neither=1, past_valid_until=2
    )
    assert team.pending == KnowledgeUpkeepCounts(
        total=2, with_basis=1, with_valid_until=1, with_both=1, with_neither=1, past_valid_until=1
    )
    assert (everywhere.active.total, everywhere.active.with_neither) == (6, 2)


def test_the_count_covers_only_what_the_scope_admits() -> None:
    async def run():
        store = InMemoryKnowledgeStore()
        for namespace, status in (
            ("team", KnowledgeStatus.ACTIVE),
            ("team", KnowledgeStatus.PENDING),
            ("elsewhere", KnowledgeStatus.ACTIVE),
        ):
            await store.create_entry(
                KnowledgeEntry(
                    id=f"{namespace}-{status.value}",
                    namespace=namespace,
                    text="A fact.",
                    status=status,
                ),
                access_scope=_SCOPE,
            )
        return await count_knowledge_upkeep(
            store,
            access_scope=KnowledgeAccessScope.for_namespace(
                "team", allowed_statuses=[KnowledgeStatus.ACTIVE]
            ),
        )

    report = asyncio.run(run())
    assert (report.active.total, report.pending.total) == (1, 0)


def test_the_count_compares_dates_with_the_time_it_is_given() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        for entry_id, until in (
            ("late", datetime(2100, 1, 1, tzinfo=UTC)),
            ("early", datetime(1990, 1, 1, tzinfo=UTC)),
        ):
            await store.create_entry(KnowledgeEntry(id=entry_id, text="A fact.", valid_until=until))
        times = (datetime(1980, 1, 1, tzinfo=UTC), None, datetime(2200, 1, 1, tzinfo=UTC))
        return [
            (await count_knowledge_upkeep(store, now=now)).active.past_valid_until for now in times
        ]

    assert asyncio.run(run()) == [0, 1, 2]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_the_count_includes_expired_entries_only_for_a_scope_that_admits_them(
    backend, tmp_path, capsys
) -> None:
    path = tmp_path / "cayu.sqlite"

    async def run():
        store = InMemoryKnowledgeStore() if backend == "memory" else SQLiteKnowledgeStore(path)
        try:
            for status in (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING):
                for name, expires in (("gone", _NOW - timedelta(days=9)), ("kept", None)):
                    entry = KnowledgeEntry(
                        id=f"{name}-{status.value}",
                        namespace="team",
                        text="A fact.",
                        status=status,
                        expires_at=expires,
                    )
                    await store.create_entry(entry, access_scope=_SCOPE)
            narrow = _SCOPE.model_copy(update={"include_expired": False})
            return [
                await count_knowledge_upkeep(store, access_scope=scope)
                for scope in (_SCOPE, narrow)
            ]
        finally:
            await _close(store)

    admits, hides = asyncio.run(run())
    assert (admits.active.total, admits.pending.total) == (2, 2)
    assert (hides.active.total, hides.pending.total) == (1, 1)
    if backend == "sqlite":
        # What the guide says of the command line's export.
        assert main(["knowledge", "export", "--status", "active", "--sqlite", str(path)]) == 0
        assert "gone-active" not in capsys.readouterr().out


def test_the_count_refuses_a_time_without_a_timezone() -> None:
    with pytest.raises(ValueError, match="timezone"):
        asyncio.run(
            count_knowledge_upkeep(
                InMemoryKnowledgeStore(access_scope=_SCOPE), now=datetime(2026, 1, 1)
            )
        )


def test_the_count_fails_rather_than_stop_short_on_an_empty_page() -> None:
    class Stuck(InMemoryKnowledgeStore):
        async def list_entries(self, query: KnowledgeListQuery, *, access_scope=None):
            return KnowledgeListResult(
                query=query, truncated=True, limit=query.limit, max_bytes=query.max_bytes
            )

    with pytest.raises(RuntimeError, match="empty page"):
        asyncio.run(count_knowledge_upkeep(Stuck(access_scope=_SCOPE)))
