"""Application-owned authorization and request-local durable execution bounds."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._task_wait import ConsumedCancellationScope

if TYPE_CHECKING:
    from cayu.sessions._access_rules import SessionAccessScope, _SessionAccessBounds
    from cayu.sessions.store import SessionStore


def encode_scope(scope) -> str:
    from cayu.sessions._access_rules import SessionAccessScope

    if type(scope) is not SessionAccessScope:
        raise TypeError("Policy must resolve a SessionAccessScope.")
    return json.dumps(asdict(scope), sort_keys=True, separators=(",", ":"))


def decode_scope(value):
    from cayu.sessions._access_rules import (
        _ACTIONS,
        SessionAccessRule,
        SessionAccessScope,
        SessionAccessSelector,
    )

    if type(value) is not dict or set(value) != {*_ACTIONS, "protected_label_keys"}:
        raise ValueError("Invalid durable resource scope.")
    return SessionAccessScope(
        **{
            action: tuple(
                SessionAccessRule(
                    selectors=tuple(
                        SessionAccessSelector(**selector) for selector in rule["selectors"]
                    ),
                    allow_all=rule["allow_all"],
                )
                for rule in value[action]
            )
            for action in _ACTIONS
        },
        protected_label_keys=tuple(value["protected_label_keys"]),
    )


@dataclass(frozen=True, slots=True)
class ResourceAccessGrant:
    """Separate application grants for each resource family; omitted families deny."""

    sessions: SessionAccessScope | None = None
    tasks: SessionAccessScope | None = None
    artifacts: SessionAccessScope | None = None
    knowledge: SessionAccessScope | None = None

    def __post_init__(self):
        from cayu.sessions._access_rules import SessionAccessScope

        for name in ("sessions", "tasks", "artifacts", "knowledge"):
            value = getattr(self, name)
            if value is None:
                object.__setattr__(self, name, SessionAccessScope())
            elif type(value) is not SessionAccessScope:
                raise TypeError("Resource grants require bounded action scopes.")


def decode_grant(value):
    if type(value) is dict and set(value) == {"sessions", "tasks", "artifacts", "knowledge"}:
        return ResourceAccessGrant(**{kind: decode_scope(scope) for kind, scope in value.items()})
    scope = decode_scope(value)
    return ResourceAccessGrant(sessions=scope, tasks=scope, artifacts=scope, knowledge=scope)


def encode_grant(grant):
    from cayu.sessions._access_rules import SessionAccessScope

    if type(grant) is SessionAccessScope:
        return encode_scope(grant)
    if type(grant) is not ResourceAccessGrant:
        raise TypeError(
            "Policy must return ResourceAccessGrant or an explicit universal action scope."
        )
    return json.dumps(
        {
            kind: json.loads(encode_scope(getattr(grant, kind)))
            for kind in ("sessions", "tasks", "artifacts", "knowledge")
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def admitted_scope(binding, kind="sessions"):
    return getattr(decode_grant(json.loads(binding.admitted_json)), kind)


@dataclass(frozen=True, slots=True)
class ResourceAccessDecision:
    """A versioned, optionally expiring decision from the trusted policy service."""

    grant: ResourceAccessGrant | SessionAccessScope
    revision: int
    valid_until: datetime | None = None

    def __post_init__(self):
        encode_grant(self.grant)
        if type(self.revision) is not int or not 0 <= self.revision <= 9007199254740991:
            raise ValueError("Policy revisions must be nonnegative portable integers.")
        if self.valid_until is not None and self.valid_until.utcoffset() is None:
            raise ValueError("Decision expiry requires an aware timestamp.")


def current_decision(value, *, minimum_revision=0):
    decision = value if type(value) is ResourceAccessDecision else ResourceAccessDecision(value, 0)
    if decision.revision < minimum_revision or (
        decision.valid_until is not None and datetime.now(UTC) >= decision.valid_until
    ):
        raise ResourceAccessDenied()
    return decision


class ResourceAccessPolicy(ABC):
    """Trusted host authority. Resolve on every boundary; no Runtime policy cache."""

    @property
    @abstractmethod
    def authority(self) -> str: ...

    @abstractmethod
    async def resolve(
        self, subject: str
    ) -> ResourceAccessDecision | ResourceAccessGrant | SessionAccessScope: ...

    async def knowledge_admission(
        self, binding: ResourceExecutionBinding
    ) -> SessionAccessScope | None:
        """The knowledge ``binding``'s work may use although it was admitted with none.

        Cayu stores the grant each piece of work was admitted with and never widens it on its
        own, so work admitted before a policy granted knowledge keeps none. An operator who
        decides otherwise records that decision where the policy can read it, and the policy
        returns here the knowledge scope that work is now admitted with. Cayu asks only for
        work whose stored grant has no knowledge, uses the answer as its admitted knowledge,
        and still intersects it with the current decision at every step; the stored binding
        doesn't change. ``None``, the default, keeps such work without knowledge.
        """

        return None


@dataclass(frozen=True, slots=True)
class _ExecutionAccess:
    binding: ResourceExecutionBinding
    policy: ResourceAccessPolicy
    labels: tuple[tuple[str, str], ...]
    store: SessionStore | None = None
    session_id: str | None = None
    creation_bounds: _SessionAccessBounds | None = None
    kind: str = "sessions"


_active: ContextVar[_ExecutionAccess | None] = ContextVar("cayu_resource_execution", default=None)


def current_execution_labels():
    active = _active.get()
    return {} if active is None else dict(active.labels)


def current_binding() -> ResourceExecutionBinding | None:
    active = _active.get()
    return None if active is None else active.binding


def _current_execution_policy() -> ResourceAccessPolicy | None:
    """Keep the caller's live policy available across a nested execution guard."""
    active = _active.get()
    return None if active is None else active.policy


async def effective_bounds(binding, policy, kind="sessions"):
    from cayu.sessions._access_rules import SessionAccessScope, _SessionAccessBounds

    if not isinstance(policy, ResourceAccessPolicy) or binding.authority != policy.authority:
        raise ResourceAccessDenied()
    current = current_decision(
        await policy.resolve(binding.subject), minimum_revision=binding.policy_revision
    ).grant
    if type(current) is ResourceAccessGrant:
        current = getattr(current, kind)
    elif type(current) is not SessionAccessScope:
        raise ResourceAccessDenied()
    admitted = admitted_scope(binding, kind)
    if kind == "knowledge" and admitted == SessionAccessScope():
        # Work admitted before its policy granted knowledge: only an operator's recorded
        # decision, which the policy reports, admits it to any.
        granted = await policy.knowledge_admission(binding)
        if granted is not None:
            if type(granted) is not SessionAccessScope:
                raise ResourceAccessDenied()
            admitted = granted
    return _SessionAccessBounds(admitted, current, binding)


def binding_sha256(binding: ResourceExecutionBinding) -> str:
    """A stable digest naming one stored admission: its authority, subject, grant and revision.

    Work started inside admitted work (child sessions, the tasks it creates) carries the same
    binding, so the digest names all of it.
    """

    from hashlib import sha256

    material = json.dumps(
        {
            "admitted": json.loads(binding.admitted_json),
            "authority": binding.authority,
            "policy_revision": binding.policy_revision,
            "subject": binding.subject,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(material.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class AdmittedWork:
    """Stored work that shares one admission: its binding and the sessions and tasks under it."""

    binding: ResourceExecutionBinding
    binding_sha256: str
    session_ids: tuple[str, ...]
    task_ids: tuple[str, ...]


async def work_admitted_without_knowledge(
    session_store, task_store=None, *, authority: str, subject: str | None = None
) -> tuple[AdmittedWork, ...]:
    """Sessions and unfinished tasks under ``authority`` whose stored grant has no knowledge.

    Grouped by admission and ordered by subject and digest. Every session counts, finished or
    not, since a finished conversation is continued by its next message; finished tasks don't
    run again and are left out. ``subject`` narrows it to one person's work. It reads every
    session and task in the stores, so it is an operator's tool, not a per-request check.
    """

    from cayu.sessions._access_rules import SessionAccessScope
    from cayu.sessions.queries import SessionOrder, SessionQuery
    from cayu.tasks.queries import TaskOrder, TaskQuery
    from cayu.tasks.records import _TERMINAL_TASK_STATUSES

    found: dict[str, tuple[ResourceExecutionBinding, list[str], list[str]]] = {}

    def note(binding, *, session_id=None, task_id=None):
        if binding is None or binding.authority != authority:
            return
        if subject is not None and binding.subject != subject:
            return
        if admitted_scope(binding, "knowledge") != SessionAccessScope():
            return
        digest = binding_sha256(binding)
        entry = found.setdefault(digest, (binding, [], []))
        if session_id is not None:
            entry[1].append(session_id)
        if task_id is not None:
            entry[2].append(task_id)

    cursor = None
    while True:
        page = await session_store.list_sessions(
            SessionQuery(limit=1000, cursor=cursor, order_by=SessionOrder.CREATED_AT_ASC)
        )
        for session in page.sessions:
            note(session.invocation.resource_access, session_id=session.id)
        cursor = page.next_cursor
        if cursor is None:
            break
    if task_store is not None:
        offset = 0
        while True:
            tasks = await task_store.list_tasks(
                TaskQuery(limit=1000, offset=offset, order_by=TaskOrder.CREATED_AT_ASC)
            )
            for task in tasks:
                if task.status not in _TERMINAL_TASK_STATUSES:
                    note(task.invocation.resource_access, task_id=task.id)
            if len(tasks) < 1000:
                break
            offset += len(tasks)
    return tuple(
        AdmittedWork(binding, digest, tuple(sessions), tuple(tasks))
        for digest, (binding, sessions, tasks) in sorted(
            found.items(), key=lambda item: (item[1][0].subject, item[0])
        )
    )


async def require_dispatch(*, require_inspection: bool = False) -> None:
    active = _active.get()
    if active is None:
        return
    bounds = await effective_bounds(active.binding, active.policy, active.kind)
    labels = dict(active.labels)
    if active.store is not None:
        if active.session_id is None:
            raise ResourceAccessDenied()
        token = _model_data_access.set(False)
        try:
            session = await active.store.load(active.session_id)
        finally:
            _model_data_access.reset(token)
        if session is None or session.invocation.resource_access != active.binding:
            raise ResourceAccessDenied()
        labels = session.labels
    if (
        not bounds.matches(labels)
        or not bounds.matches(labels, "execute")
        or (require_inspection and not bounds.matches(labels, "inspect_state"))
    ):
        raise ResourceAccessDenied()


@asynccontextmanager
async def execution_access(
    binding, policy, labels, *, store=None, session_id=None, kind="sessions", action="execute"
):
    """Reconstruct only from stored authority or a trusted host admission."""
    if store is not None and type(store).__dict__.get("session_access_version") != 1:
        raise NotImplementedError("Store cannot enforce resource execution access.")
    outer = _active.get()
    if binding is None:
        if outer is None:
            yield
            return
        binding = outer.binding
    elif outer is not None and binding != outer.binding:
        # A child cannot switch to another subject or admitted maximum.
        raise ResourceAccessDenied()
    bounds = await effective_bounds(binding, policy, kind)
    if not bounds.matches(labels) or not bounds.matches(labels, action):
        raise ResourceAccessDenied()
    token = _active.set(
        _ExecutionAccess(binding, policy, tuple(labels.items()), store, session_id, bounds, kind)
    )
    try:
        yield
    finally:
        _active.reset(token)


async def guard_stream(stream, *, binding, policy, labels, store=None, session_id=None):
    """Bind only while driving the producer, never across a caller-facing yield."""
    iterator = aiter(stream)
    try:
        while True:
            async with execution_access(
                binding, policy, labels, store=store, session_id=session_id
            ):
                data_token = _model_data_access.set(False)
                try:
                    try:
                        event = await anext(iterator)
                    except StopAsyncIteration:
                        return
                    await require_dispatch()
                finally:
                    _model_data_access.reset(data_token)
            yield event
    finally:
        # Closing may settle work already dispatched. It must not require a new
        # grant just to release leases, but any new dispatch still revalidates.
        token = _active.set(
            _ExecutionAccess(binding, policy, tuple(labels.items()), store, session_id)
        )
        data_token = _model_data_access.set(False)
        try:
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()
        finally:
            _model_data_access.reset(data_token)
            _active.reset(token)


def current_creation_bounds():
    active = _active.get()
    if active is not None and active.creation_bounds is None:
        raise ResourceAccessDenied()
    return None if active is None else active.creation_bounds


class ScopedCayuAccess:
    """Application-admitted access; construct through ``await app.access(subject)``.

    The subject must already be authenticated by the host. HTTP bodies, model
    arguments and serialized bindings are never inputs to this constructor.
    """

    def __init__(self, app, binding):
        self.__app = app
        self.__binding = binding

    @property
    def subject(self) -> str:
        """The subject the host authenticated and the policy admitted."""

        return self.__binding.subject

    @property
    def inbox(self):
        """This subject's inbox: the approvals and questions it may decide.

        A ``cayu.server.scoped_inbox.ScopedInboxAccess``, which needs the server extra.
        The subject may decide an item when it may continue the item's session, as
        ``resume`` requires.
        """

        try:
            from cayu.server.scoped_inbox import ScopedInboxAccess
        except ModuleNotFoundError as exc:
            if (exc.name or "").partition(".")[0] not in {"fastapi", "starlette", "pydantic"}:
                raise
            raise RuntimeError(
                'The scoped inbox needs the server extra. Install it with: pip install "cayu[server]"'
            ) from exc
        return ScopedInboxAccess(self.__app, self)

    async def require_continuation(self, session):
        """Refuse with ``ResourceAccessDenied`` unless this subject may continue ``session``.

        Its stored resource binding must name this subject under the same authority,
        and the subject's current decision must cover its labels for ``execute``. A
        controller's overlay fork continues only through that controller. Returns the
        stored binding, which the continuation runs under.
        """

        from cayu.sessions.fork_overlays import fork_overlay_record_from_metadata

        if fork_overlay_record_from_metadata(session.metadata) is not None:
            raise ResourceAccessDenied()
        stored_binding = session.invocation.resource_access
        if stored_binding is None or (stored_binding.authority, stored_binding.subject) != (
            self.__binding.authority,
            self.__binding.subject,
        ):
            raise ResourceAccessDenied()
        bounds = await effective_bounds(self.__binding, self.__app.resource_access_policy)
        if not bounds.matches(session.labels, "execute"):
            raise ResourceAccessDenied()
        return stored_binding

    async def _current(self, kind="sessions"):
        return (
            await effective_bounds(self.__binding, self.__app.resource_access_policy, kind)
        ).current

    @property
    def sessions(self):
        from cayu.sessions.access import ScopedSessionAccess

        return ScopedSessionAccess(
            self.__app.session_store,
            admitted=admitted_scope(self.__binding),
            resolve=self._current,
            execution_binding=self.__binding,
        )

    @property
    def tasks(self):
        from cayu.tasks.access import ScopedTaskAccess

        return ScopedTaskAccess(
            self.__app.task_store,
            admitted=admitted_scope(self.__binding, "tasks"),
            resolve=lambda: self._current("tasks"),
            execution_binding=self.__binding,
            policy=self.__app.resource_access_policy,
        )

    def knowledge(self, *, access_scope=None):
        from cayu.knowledge.access import ScopedKnowledgeAccess

        return ScopedKnowledgeAccess(
            self.__app.knowledge_store,
            binding=self.__binding,
            policy=self.__app.resource_access_policy,
            access_scope=access_scope,
        )

    def artifacts(self, store, *, environment_name: str):
        from cayu.artifacts.access import ScopedArtifactAccess

        return ScopedArtifactAccess(
            store,
            admitted=admitted_scope(self.__binding, "artifacts"),
            resolve=lambda: self._current("artifacts"),
            environment_name=environment_name,
        )

    async def run(self, request):
        from contextlib import aclosing
        from uuid import uuid4

        from cayu.sessions.requests import RunRequest, copy_run_request

        if type(request) is not RunRequest:
            raise TypeError("Scoped runs require RunRequest.")
        request = copy_run_request(request)
        if request.session_id is None:
            request = request.model_copy(update={"session_id": str(uuid4())})
        async with aclosing(
            guard_stream(
                self.__app.run(request),
                binding=self.__binding,
                policy=self.__app.resource_access_policy,
                labels=request.labels,
            )
        ) as stream:
            async for event in stream:
                yield event

    async def resume(self, request):
        from contextlib import aclosing

        from cayu.sessions.requests import ResumeRequest

        if type(request) is not ResumeRequest:
            raise TypeError("Scoped resume requires ResumeRequest.")
        private_id = await self.__app._resolve_public_session_id(request.session_id)
        request = request.model_copy(update={"session_id": private_id})
        session = await self.sessions.load(private_id)
        stored_binding = await self.require_continuation(session)
        async with aclosing(
            guard_stream(
                self.__app.resume(request),
                binding=stored_binding,
                policy=self.__app.resource_access_policy,
                labels=session.labels,
            )
        ) as stream:
            async for event in stream:
                yield event

    async def recover(self, request):
        from cayu.sessions.recovery import IncompleteSessionRecoveryRequest

        if type(request) is not IncompleteSessionRecoveryRequest:
            raise TypeError("Scoped recovery requires IncompleteSessionRecoveryRequest.")
        private_id = await self.__app._resolve_public_session_id(request.session_id)
        session = await self.sessions.load(private_id)
        from cayu.sessions.fork_overlays import fork_overlay_record_from_metadata

        if fork_overlay_record_from_metadata(session.metadata) is not None:
            # Recovery can continue a run, so it follows the same rule as resume.
            raise ResourceAccessDenied()
        binding = session.invocation.resource_access
        if binding is None or (binding.authority, binding.subject) != (
            self.__binding.authority,
            self.__binding.subject,
        ):
            raise ResourceAccessDenied()
        bounds = await effective_bounds(self.__binding, self.__app.resource_access_policy)
        bounds.require_action(session, "execute")
        async with execution_access(
            binding,
            self.__app.resource_access_policy,
            session.labels,
            store=self.__app.session_store,
            session_id=private_id,
        ):
            result = await self.__app.recover_incomplete_session(
                request.model_copy(update={"session_id": private_id})
            )
            await require_dispatch()
            return result

    async def enqueue_session_message(self, request, *, context):
        return await self.sessions._query(
            lambda: self.__app.enqueue_session_message(request, context=context)
        )

    async def inspect_session_messages(self, query, *, context):
        return await self.sessions._query(
            lambda: self.__app.inspect_session_messages(query, context=context)
        )

    async def apply_session_message_action(self, request, *, context):
        return await self.sessions._query(
            lambda: self.__app.apply_session_message_action(request, context=context)
        )

    async def snapshot_session_message_source(self, session_id, *, context):
        return await self.sessions._query(
            lambda: self.__app.snapshot_session_message_source(session_id, context=context)
        )

    async def append_peer_content(self, request, *, context, text=None):
        return await self.sessions._query(
            lambda: self.__app.append_peer_content(request, context=context, text=text)
        )

    async def revalidate_delivery(self, event):
        private_id = await self.__app._resolve_public_session_id(event.session_id)
        session = await self.sessions.load(private_id)
        bounds = await effective_bounds(self.__binding, self.__app.resource_access_policy)
        bounds.require_action(session, "execute")
        binding = session.invocation.resource_access
        if binding is None:
            raise ResourceAccessDenied()
        durable = await effective_bounds(binding, self.__app.resource_access_policy)
        durable.require_action(session, "execute")

    async def fork(self, request):
        from contextlib import aclosing

        from cayu.sessions.requests import ForkSessionRequest

        if type(request) is not ForkSessionRequest:
            raise TypeError("Scoped forks require ForkSessionRequest.")
        private_id = await self.__app._resolve_public_session_id(request.source_session_id)
        request = request.model_copy(update={"source_session_id": private_id})
        source = await self.sessions.load(private_id)
        binding = source.invocation.resource_access
        if binding is None or (binding.authority, binding.subject) != (
            self.__binding.authority,
            self.__binding.subject,
        ):
            raise ResourceAccessDenied()
        bounds = await effective_bounds(self.__binding, self.__app.resource_access_policy)
        if not bounds.matches(source.labels, "create"):
            raise ResourceAccessDenied()
        async with aclosing(
            guard_stream(
                self.__app.fork_session(request),
                binding=binding,
                policy=self.__app.resource_access_policy,
                labels=source.labels,
            )
        ) as stream:
            async for event in stream:
                yield event


async def admit_access(app, subject):
    if type(app.session_store).__dict__.get("session_access_version") != 1:
        raise NotImplementedError("Store cannot enforce scoped application access.")
    if (
        app.knowledge_store is not None
        and type(app.knowledge_store).__dict__.get("resource_knowledge_access_version") != 1
    ):
        raise NotImplementedError("Knowledge store cannot enforce scoped application access.")
    policy = app.resource_access_policy
    if not isinstance(policy, ResourceAccessPolicy):
        raise ResourceAccessDenied()
    decision = current_decision(await policy.resolve(subject))
    scope = decision.grant
    binding = ResourceExecutionBinding(
        authority=policy.authority,
        subject=subject,
        admitted_json=encode_grant(scope),
        policy_revision=decision.revision,
    )
    return ScopedCayuAccess(app, binding)


_model_data_access: ContextVar[bool] = ContextVar("resource_model_data_access", default=False)


@asynccontextmanager
async def model_data_access():
    token = _model_data_access.set(True)
    try:
        yield
    finally:
        _model_data_access.reset(token)


@asynccontextmanager
async def _runtime_owned_store_access():
    """Lift model-facing store restrictions for one Cayu-owned bookkeeping call."""
    token = _model_data_access.set(False)
    try:
        yield
    finally:
        _model_data_access.reset(token)


async def current_data_bounds(kind="sessions"):
    execution = _active.get()
    if execution is None or not _model_data_access.get():
        return None
    await require_dispatch()
    return await effective_bounds(execution.binding, execution.policy, kind)


@asynccontextmanager
async def recovery_access(session, policy, store):
    """Retain authority during settlement; new work still requires dispatch admission.

    Installing the stored bound does not authorize business work. This lets
    recovery release leases and record already-known outcomes after revocation.
    """
    binding = session.invocation.resource_access
    outer = _active.get()
    if binding is None:
        if outer is not None:
            raise ResourceAccessDenied()
        yield
        return
    if outer is not None and outer.binding != binding:
        raise ResourceAccessDenied()
    token = _active.set(
        _ExecutionAccess(binding, policy, tuple(session.labels.items()), store, session.id)
    )
    data_token = _model_data_access.set(False)
    try:
        yield
    finally:
        _model_data_access.reset(data_token)
        _active.reset(token)


def resource_recovery(operation):
    from functools import wraps

    @wraps(operation)
    async def recover(self, *, session, **kwargs):
        async with recovery_access(session, self._resource_access_policy, self._session_store):
            return await operation(self, session=session, **kwargs)

    return recover


def runtime_stream_entrance(operation):
    """Separate runtime bookkeeping from model-controlled native store calls."""
    from functools import wraps

    @wraps(operation)
    async def stream(self, *args, **kwargs):
        try:
            iterator = aiter(operation(self, *args, **kwargs))
        finally:
            # The owning entrance sanitizes rejected inputs. Do not retain a
            # second raw copy in this wrapper's propagated traceback.
            del args, kwargs
        # A cancellation this stream consumes and handles stays with it: the
        # caller's next stream in the same task starts without one.
        cancellation_scope = ConsumedCancellationScope()
        try:
            advance = anext(iterator)
            while True:
                token = _model_data_access.set(False)
                try:
                    try:
                        with cancellation_scope.step():
                            event = await advance
                    except StopAsyncIteration:
                        return
                finally:
                    _model_data_access.reset(token)
                try:
                    yield event
                except GeneratorExit:
                    raise
                except BaseException as error:
                    # Forward injected failures to the real stream owner so
                    # its cleanup preserves the original signal and causes.
                    advance = iterator.athrow(error)
                else:
                    advance = anext(iterator)
        finally:
            token = _model_data_access.set(False)
            try:
                with cancellation_scope.step():
                    await iterator.aclose()
            finally:
                _model_data_access.reset(token)

    return stream


async def restore_session_stream(stream, *, session, policy, store):
    """Restore the exact owner on every internal continuation, including forks.

    Internal settlement can advance after revocation. Dispatch and scoped data
    operations still require fresh permission; public delivery has its own guard.
    """
    iterator = aiter(stream)
    try:
        while True:
            async with recovery_access(session, policy, store):
                try:
                    event = await anext(iterator)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        async with recovery_access(session, policy, store):
            await iterator.aclose()


class ResourceSessionStream:
    """Restore current application resource authority before advancing a stream."""

    def __init__(
        self,
        *,
        get_store: Callable[[], SessionStore],
        get_policy: Callable[[], ResourceAccessPolicy | None],
    ) -> None:
        self._get_store = get_store
        self._get_policy = get_policy

    async def restore(self, stream, session_id):
        store = self._get_store()
        session = await store.load(session_id)
        binding = None if session is None else session.invocation.resource_access
        if binding is None:
            if current_binding() is not None:
                await stream.aclose()
                raise ResourceAccessDenied()
            return stream
        assert session is not None
        return guard_stream(
            stream,
            binding=binding,
            policy=self._get_policy(),
            labels=session.labels,
            store=self._get_store(),
            session_id=session.id,
        )
