"""Provider-neutral handoff of human-attention observations to an HTTP receiver.

An application that wants people told about paused actions composes three parts:

* ``HumanAttentionHandoffSink``: an ``EventSink`` that, on a committed attention lifecycle
  event, projects the session's current pending actions and hands the observations to the
  receiver. ``emit`` returns only after the receiver acknowledged durable acceptance, so
  Runtime's persisted side-effect delivery retries anything else.
* ``HumanAttentionHandoff.reconcile_once``: bounded repair. A paginated
  ``query_pending_actions`` scan resuming from a cursor the receiver persisted, an exact
  ``get_human_attention_state`` check of every request the receiver still holds open, and
  a pass report.
* ``HumanAttentionReceiver``: the HTTP client for the ``cayu.human-attention-handoff/v1``
  receiver protocol documented in ``docs/runtime-contracts.md``.

A session whose metadata sets ``cayu:attention_handoff`` to ``False`` is never handed off,
nor is an eval trial (runtime-owned metadata ``cayu:eval_trial``, which only the eval
runner causes), nor any session created under either as a child or fork: the runtime
copies both marks to such a session when it creates it. Trials run in the deployed
application but have nobody to answer them. A fork controller's fork isn't handed off
either: its gates wait for its controller, not for a person.

When the application keeps notices (``CayuApp(notice_store=...)``, ``cayu.notices``) and the
receiver's state says it takes them (``"notices": true``), each repair pass also hands it
the open notices ordered by key: their inbox item id, key, occurrence, severity and when
they opened. A receiver that also says it takes pages (``"notice_pages": true``) gets every
open notice, ``MAX_OBSERVATIONS`` per call; any other gets one call with the first page,
marked incomplete when more are open, and the pass reports ``notices_unpaged``. A receiver
that says it takes them (``"notice_details": true``) also gets each notice's role, agent,
link and fields; any other gets the notices without them. A notice
raised, resolved or acknowledged wakes the repair loop.

When the application keeps knowledge and the receiver's state says it takes it
(``"knowledge": true``), the handoff also hands it the pending knowledge proposals a person
reviews: inbox item id, entry id and revision, when each was proposed and when it expires.
Each call names the knowledge store's newest change and the version of the list, and the
receiver answers in its state those of its last complete list (``knowledge_sequence``,
``knowledge_version``). While they are the same nothing is listed or sent, so an idle pass costs one indexed read.
It also answers the newest one it was sent (``knowledge_newest``), which a list that starts
over must name.

The repair loop runs in one long-lived process, usually the server. A worker that wakes
alone and stops must hand over what it changed itself, so ``hand_off_changes`` also runs
when a session's run ends and when an until-idle worker returns.

Only identities and Runtime-owned facts leave the process: the exact attention reference,
Runtime's fixed summary, the observed state and reason, the agent name, and an
application-owned requester reference read from a session label. Never question text,
choices, tool arguments or exception text. A notice's role, agent, link and fields are the
application's own words, redacted, and go only to a receiver that says it takes them.
Nothing here answers, approves, retries a tool or resumes a session; resolution stays with
Runtime's exact-action APIs.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextvars import Context
from typing import TYPE_CHECKING, Any, TypeVar

import httpx

from cayu._version import __version__
from cayu.observability.events import EventSink
from cayu.runtime.human_attention import HumanAttentionReference, HumanAttentionRequest
from cayu.sessions._run_identity import ATTENTION_HANDOFF_METADATA_KEY, attention_withheld
from cayu.sessions.pending_action_contracts import (
    PendingActionQuery,
    PendingActionRecord,
    PendingActionResultTooLarge,
)
from cayu.sessions.records import PendingActionKind, PendingActionSession

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.events import Event
    from cayu.knowledge.base import KnowledgeStore
    from cayu.notices import Notice

PROTOCOL = "cayu.human-attention-handoff/v1"
URL_ENVIRONMENT = "CAYU_ATTENTION_HANDOFF_URL"
TOKEN_ENVIRONMENT = "CAYU_ATTENTION_HANDOFF_TOKEN"
#: Session metadata that, set to ``False``, keeps the session and the sessions under it
#: from the receiver.
METADATA_KEY = ATTENTION_HANDOFF_METADATA_KEY
MAX_OBSERVATIONS = 200
#: How much knowledge text one page may read, as the inbox's own listing.
_KNOWLEDGE_PAGE_MAX_BYTES = 262_144
DEFAULT_RECONCILE_INTERVAL_SECONDS = 300.0

# Events that can open or settle an attention request: always synchronized.
LIFECYCLE_EVENTS = frozenset(
    {
        "session.awaiting_user_input",
        "session.interrupted",
        "session.delegated_action.updated",
        "session.resumed",
        "session.completed",
        "session.failed",
        "tool.call.approval_requested",
        "tool.call.approved",
        "tool.call.approval_denied",
        "tool.call.approval_expired",
    }
)
# The end of a run, after which its process may stop: what the run raised or proposed is
# handed over too.
RUN_ENDED_EVENTS = frozenset({"session.interrupted", "session.completed", "session.failed"})
# Frequent events that can only settle a request (manual recovery): synchronized only for
# sessions this process knows to hold an open request. The reconciler covers the rest.
FOLLOW_UP_EVENTS = frozenset(
    {"session.checkpointed", "tool.call.completed", "tool.call.blocked", "tool.call.failed"}
)
# A receiver declining a producer or batch. Retrying the same event cannot succeed.
DECLINED_STATUSES = frozenset({401, 403, 409})
_REQUESTER_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@+=-]{0,199}")
_MAX_PARENT_DEPTH = 8
_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


class HumanAttentionHandoffError(RuntimeError):
    """The receiver did not durably accept a call. Never contains the credential."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code

    @property
    def declined(self) -> bool:
        return self.status in DECLINED_STATUSES


class HumanAttentionReceiver:
    """Authenticated client for one ``cayu.human-attention-handoff/v1`` receiver."""

    def __init__(
        self,
        *,
        url: str,
        token: str,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        if not url.startswith(("https://", "http://")):
            raise ValueError("The human-attention receiver URL must be http(s).")
        if not token:
            raise ValueError("The human-attention receiver token must not be empty.")
        self._url = url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"}
        self._transport = transport
        self._timeout = timeout_seconds

    def __repr__(self) -> str:
        return f"HumanAttentionReceiver(url={self._url!r})"

    async def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=self._timeout, headers=self._headers
            ) as client:
                response = await client.request(method, f"{self._url}/{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise HumanAttentionHandoffError(
                f"The human-attention receiver is unreachable ({type(exc).__name__})."
            ) from exc
        if not 200 <= response.status_code < 300:
            code = None
            with contextlib.suppress(ValueError, AttributeError, TypeError):
                detail = response.json().get("detail")
                code = detail.get("code") if isinstance(detail, dict) else None
            raise HumanAttentionHandoffError(
                f"The human-attention receiver answered {response.status_code}.",
                status=response.status_code,
                code=code if isinstance(code, str) else None,
            )
        if response.status_code == 204 or not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise HumanAttentionHandoffError(
                "The human-attention receiver answered with invalid JSON."
            ) from exc

    async def state(self) -> dict[str, Any]:
        return _mapping(await self._call("GET", "state"))

    async def observations(
        self,
        observations: list[dict[str, Any]],
        *,
        session_scope: Mapping[str, Any] | None = None,
        scan: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if len(observations) > MAX_OBSERVATIONS:
            raise ValueError(f"Submit at most {MAX_OBSERVATIONS} observations at once.")
        body: dict[str, Any] = {
            "observations": observations,
            "protocol": PROTOCOL,
            "runtime_version": __version__,
        }
        if session_scope is not None:
            body["session_scope"] = dict(session_scope)
        if scan is not None:
            body["scan"] = dict(scan)
        return _mapping(await self._call("POST", "observations", json=body))

    async def references(
        self, *, after: str | None = None, session_id: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if after is not None:
            params["after"] = after
        if session_id is not None:
            params["session_id"] = session_id
        return _mapping(await self._call("GET", "references", params=params))

    async def notices(
        self,
        notices: list[dict[str, Any]],
        *,
        complete: bool,
        paged: bool = False,
        after: str | None = None,
    ) -> dict[str, Any]:
        """Hand over open notices; ``paged`` only to a receiver that takes pages."""

        if len(notices) > MAX_OBSERVATIONS:
            raise ValueError(f"Submit at most {MAX_OBSERVATIONS} notices at once.")
        body: dict[str, Any] = {"after": after} if paged else {}
        body |= {
            "complete": complete,
            "notices": notices,
            "protocol": PROTOCOL,
            "runtime_version": __version__,
        }
        return _mapping(await self._call("POST", "notices", json=body))

    async def knowledge(
        self,
        proposals: list[dict[str, Any]],
        *,
        sequence: int,
        version: str,
        complete: bool,
        replaces: int | None = None,
    ) -> dict[str, Any]:
        """Hand over pending knowledge proposals, as of the store's change ``sequence``.

        ``version`` tells this list from another of the same ``sequence``. ``replaces``
        starts it over in place of the list of that sequence, if that is still the newest
        one the receiver was sent.
        """

        if len(proposals) > MAX_OBSERVATIONS:
            raise ValueError(f"Submit at most {MAX_OBSERVATIONS} proposals at once.")
        body = {
            "complete": complete,
            "proposals": proposals,
            "protocol": PROTOCOL,
            "replaces": replaces,
            "runtime_version": __version__,
            "sequence": sequence,
            "version": version,
        }
        return _mapping(await self._call("POST", "knowledge", json=body))

    async def reconciliation(self, report: Mapping[str, Any]) -> dict[str, Any]:
        body = {"protocol": PROTOCOL, "runtime_version": __version__, **report}
        return _mapping(await self._call("POST", "reconciliations", json=body))


def _mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HumanAttentionHandoffError("The human-attention receiver answered a non-object.")
    return value


def _delegated(action: PendingActionRecord) -> bool:
    return action.kind is PendingActionKind.DELEGATED_ACTION


class HumanAttentionHandoffSink(EventSink):
    """Hands committed attention lifecycle events to the receiver before acknowledging."""

    def __init__(self, handoff: HumanAttentionHandoff) -> None:
        self._handoff = handoff

    async def emit(self, event: Event) -> None:
        event_type = str(event.type)
        session_id = event.session_id
        if not session_id or event_type not in LIFECYCLE_EVENTS | FOLLOW_UP_EVENTS:
            return
        if event_type in FOLLOW_UP_EVENTS and not self._handoff.may_be_open(session_id):
            return
        try:
            await self._handoff.sync_session(session_id)
            if event_type in RUN_ENDED_EVENTS:
                await self._handoff.hand_off_changes()
        except HumanAttentionHandoffError as exc:
            if exc.declined:
                # Revoked credential, unsupported protocol or identity conflict: retrying
                # this event cannot succeed. The reconciler reports the condition.
                _LOG.warning(
                    "Human-attention receiver declined a handoff (status %s, code %s).",
                    exc.status,
                    exc.code,
                )
                return
            # Otherwise Runtime's persisted delivery retries the event; nothing is lost.
            raise


class HumanAttentionHandoff:
    """Hand committed human-attention observations to a receiver, and repair the gaps."""

    def __init__(
        self,
        receiver: HumanAttentionReceiver | None,
        *,
        requester_label: str | None = "requester",
        page_size: int = 200,
        max_pages: int = 32,
        failure_backoff_seconds: float = 30.0,
        recover_event_side_effects: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 1 <= page_size <= 200 or not 1 <= max_pages <= 1000:
            raise ValueError("page_size must be 1-200 and max_pages 1-1000.")
        if failure_backoff_seconds < 0:
            raise ValueError("failure_backoff_seconds must not be negative.")
        self._receiver = receiver
        self._requester_label = requester_label
        self._page_size = page_size
        self._max_pages = max_pages
        self._failure_backoff = failure_backoff_seconds
        self._recover = recover_event_side_effects
        self._clock = clock
        self._app: CayuApp | None = None
        self._failed_until = 0.0
        self._open_sessions: set[str] = set()
        self._wake = asyncio.Event()
        self._verify_after: str | None = None
        self._notices_pending = False
        # One list of notices or knowledge is read and sent at a time, so an older one
        # never arrives after a newer.
        self._lists = asyncio.Lock()
        # The knowledge change the receiver's list is of, the version of the list at the
        # last change asked about, and when to ask again whether a receiver that didn't
        # take knowledge does now.
        self._knowledge_handed: int | None = None
        self._knowledge_version: tuple[int, str] | None = None
        self._ask_knowledge_at = 0.0

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None, **options: Any
    ) -> HumanAttentionHandoff:
        """Configure from ``CAYU_ATTENTION_HANDOFF_URL`` and ``..._TOKEN``; inert without."""

        environ = os.environ if environ is None else environ
        url = environ.get(URL_ENVIRONMENT, "").strip()
        token = environ.get(TOKEN_ENVIRONMENT, "").strip()
        if bool(url) != bool(token):
            raise ValueError(f"{URL_ENVIRONMENT} and {TOKEN_ENVIRONMENT} must be set together.")
        receiver = HumanAttentionReceiver(url=url, token=token) if url else None
        return cls(receiver, **options)

    @property
    def enabled(self) -> bool:
        return self._receiver is not None

    def event_sinks(self) -> list[EventSink]:
        """The sink for ``CayuApp(event_sinks=...)``; empty when not configured."""

        return [HumanAttentionHandoffSink(self)] if self.enabled else []

    def require_bindable(self, app: CayuApp) -> None:
        """Refuse an application other than the one this handoff already reports."""

        if self._app is not None and self._app is not app:
            raise ValueError("This human-attention handoff is already bound to another CayuApp.")

    def bind(self, app: CayuApp) -> None:
        """Bind to the one application whose sessions this handoff reports."""

        self.require_bindable(app)
        self._app = app
        # Told of the app's notices and decisions, also when only its sink was composed.
        app._bound_attention_handoff = self

    def may_be_open(self, session_id: str) -> bool:
        return session_id in self._open_sessions

    def notices_changed(self) -> None:
        """A notice was raised, resolved or acknowledged: hand the open ones over soon."""

        self._notices_pending = True
        self._wake.set()

    def knowledge_decided(self) -> None:
        """A person decided a knowledge proposal: run a repair pass soon."""

        self._wake.set()

    # Handoff -----------------------------------------------------------------------------

    def _require(self) -> tuple[HumanAttentionReceiver, CayuApp]:
        if self._receiver is None or self._app is None:
            raise RuntimeError("HumanAttentionHandoff must be configured and bound to a CayuApp.")
        if self._clock() < self._failed_until:
            # Fail fast while the receiver is failing; Runtime retries the delivery later.
            raise HumanAttentionHandoffError(
                "The human-attention receiver failed recently; retrying later."
            )
        return self._receiver, self._app

    async def _guarded(self, call: Awaitable[_T]) -> _T:
        try:
            return await call
        except HumanAttentionHandoffError as exc:
            if exc.status is None or exc.status >= 500:
                self._failed_until = self._clock() + self._failure_backoff
            raise

    async def sync_session(self, session_id: str) -> None:
        """Synchronize one session's current actions; raise unless the receiver accepted."""

        receiver, app = self._require()
        store = app.session_store
        session = await store.load(session_id)
        if session is None:
            # Not a session identity this store knows: leave it to the repair scan.
            self._wake.set()
            return
        if attention_withheld(session):
            self._open_sessions.discard(session_id)
            return
        page = await store.query_pending_actions(
            PendingActionQuery(session_id=session_id, limit=200)
        )
        complete = not page.issues and not page.has_more
        observations: list[dict[str, Any]] = []
        for action in page.actions:
            observed = await self._observe_action(action)
            if observed is None:
                complete = complete and _delegated(action)
                continue
            if observed["state"] == "unavailable":
                complete = False
            observations.append(observed)
        response = await self._guarded(
            receiver.observations(
                observations, session_scope={"complete": complete, "session_id": session_id}
            )
        )
        verify = [await self._observe_reference(item) for item in _items(response, "verify")]
        if verify:
            await self._guarded(receiver.observations(verify))
        if any(item["state"] == "active" for item in observations + verify):
            self._open_sessions.add(session_id)
        elif complete:
            self._open_sessions.discard(session_id)

    async def _observe_action(self, action: PendingActionRecord) -> dict[str, Any] | None:
        assert self._app is not None
        request = HumanAttentionRequest.from_pending_action(action)
        if request is None:
            # A delegated parent is navigation only; its child is observed under the
            # child's own attention identity, so one request never appears twice.
            return None
        state = await self._app.get_human_attention_state(request.reference)
        return {
            "agent_name": action.session.agent_name,
            "reason": state.reason,
            "reference": request.reference.model_dump(mode="json"),
            "requester_ref": await self._requester(action.session)
            if state.state == "active"
            else None,
            "state": state.state,
            "summary": request.summary,
        }

    async def _observe_reference(self, item: object) -> dict[str, Any]:
        assert self._app is not None
        # Validation recomputes the attention identity; Runtime rechecks the incarnation.
        reference = HumanAttentionReference.model_validate(item)
        state = await self._app.get_human_attention_state(reference)
        return {
            "reason": state.reason,
            "reference": reference.model_dump(mode="json"),
            "state": state.state,
        }

    async def _requester(self, session: PendingActionSession) -> str | None:
        """The application-owned requester reference from a session label, if any.

        Set it from application code (``RunRequest(labels=...)``), never from model output.
        A delegated child inherits its nearest ancestor's reference.
        """

        label = self._requester_label
        if label is None or self._app is None:
            return None
        current, parent = dict(session.labels), session.parent_session_id
        for _ in range(_MAX_PARENT_DEPTH):
            value = current.get(label)
            if value is not None:
                if _REQUESTER_REF.fullmatch(value) is None:
                    _LOG.warning("Ignoring a requester label the receiver protocol cannot carry.")
                    return None
                return value
            if parent is None:
                return None
            loaded = await self._app.session_store.load(parent)
            if loaded is None:
                return None
            current, parent = dict(loaded.labels), loaded.parent_session_id
        return None

    # Repair ------------------------------------------------------------------------------

    async def reconcile_once(self) -> dict[str, Any]:
        """One bounded repair pass. Returns the receiver's answer to the pass report."""

        receiver, app = self._require()
        if self._recover:
            await app.recover_persisted_event_side_effects(limit=200)
        state = await self._guarded(receiver.state())
        cursor = state.get("scan_cursor")
        cursor = cursor if isinstance(cursor, str) and cursor else None
        issues: set[str] = set()
        pages = observed = 0
        scan_complete = False
        clean = True
        reset = False
        withheld: dict[str, bool] = {}
        while pages < self._max_pages:
            try:
                page = await app.session_store.query_pending_actions(
                    PendingActionQuery(cursor=cursor, limit=self._page_size)
                )
            except PendingActionResultTooLarge:
                issues.add("page_too_large")
                break
            except ValueError:
                if cursor is None or reset:
                    raise
                # A cursor from an older pass the store no longer accepts: start over once.
                cursor, reset, clean = None, True, True
                issues.add("scan_cursor_reset")
                continue
            pages += 1
            if page.issues:
                clean = False
                issues.add("pending_action_issues")
            observations = []
            for action in page.actions:
                session_id = action.session.id
                if session_id not in withheld:
                    session = await app.session_store.load(session_id)
                    withheld[session_id] = session is not None and attention_withheld(session)
                if withheld[session_id]:
                    continue
                item = await self._observe_action(action)
                if item is None:
                    if not _delegated(action):
                        clean = False
                        issues.add("unprojectable_action")
                    continue
                if item["state"] == "unavailable":
                    clean = False
                    issues.add("attention_unavailable")
                elif item["state"] == "active":
                    self._open_sessions.add(item["reference"]["session_id"])
                observations.append(item)
            next_cursor = page.next_cursor
            if next_cursor is not None and next_cursor == cursor:
                issues.add("repeated_cursor")
                break
            done = next_cursor is None
            if done and page.has_more:
                clean = False
                issues.add("incomplete_page")
            scan_complete = done and clean
            await self._guarded(
                receiver.observations(
                    observations,
                    scan={"complete": scan_complete, "cursor": None if done else next_cursor},
                )
            )
            observed += len(observations)
            cursor = next_cursor
            if done:
                break
        # The exact state of everything the receiver still holds open, independent of
        # the scan, so a missed closure event is repaired too.
        verify_complete = False
        verify_clean = True
        after = self._verify_after
        for _ in range(self._max_pages):
            listed = await self._guarded(receiver.references(after=after, limit=100))
            observations = [await self._observe_reference(item) for item in _items(listed, "items")]
            for item in observations:
                if item["state"] == "unavailable":
                    verify_clean = False
                    issues.add("attention_unavailable")
                elif item["state"] == "active":
                    self._open_sessions.add(item["reference"]["session_id"])
            if observations:
                await self._guarded(receiver.observations(observations))
                observed += len(observations)
            next_after = listed.get("next_after")
            if isinstance(next_after, str) and next_after == after:
                issues.add("repeated_reference_cursor")
                break
            # Advance only after durable acceptance. Keep bounded passes moving past
            # long-lived open requests; wrap at the end to revisit earlier entries.
            after = next_after if isinstance(next_after, str) else None
            self._verify_after = after
            if after is None:
                verify_complete = verify_clean
                break
        async with self._lists:
            if not await self._hand_off_open_notices(receiver, app, state):
                # The receiver takes one call, so the notices after its first page
                # aren't handed over until it takes pages (``notice_pages``).
                issues.add("notices_unpaged")
            if not await self._try_knowledge(receiver, app, state, repair=True):
                issues.add("knowledge_unavailable")
        return await self._guarded(
            receiver.reconciliation(
                {
                    "issues": sorted(issues),
                    "observed": observed,
                    "pages": pages,
                    "scan_complete": scan_complete,
                    "verify_complete": verify_complete,
                }
            )
        )

    async def hand_off_changes(self) -> None:
        """Hand over the notices this process changed and the knowledge proposals that
        changed since the receiver's list; does nothing when neither did.

        For a process that doesn't run the repair loop and may stop soon. Raises
        ``HumanAttentionHandoffError`` unless the receiver accepted.
        """

        if self._receiver is None:
            return
        receiver, app = self._require()
        async with self._lists:
            if not self._notices_pending and not await self._knowledge_changed(app):
                return
            state = await self._guarded(receiver.state())
            try:
                await self._hand_off_open_notices(receiver, app, state)
            except HumanAttentionHandoffError:
                raise
            except Exception as exc:
                _LOG.warning("Reading open notices failed (%s).", type(exc).__name__)
            await self._try_knowledge(receiver, app, state)

    async def _knowledge_changed(self, app: CayuApp) -> bool:
        store = app.knowledge_store
        if self._clock() < self._ask_knowledge_at:
            return False
        if store is None:
            # Said once that there is none.
            return self._knowledge_handed is None
        try:
            return await _unscoped(store.newest_change_sequence()) != self._knowledge_handed
        except Exception as exc:
            _LOG.warning("Reading what changed in knowledge failed (%s).", type(exc).__name__)
            return False

    async def _try_knowledge(
        self,
        receiver: HumanAttentionReceiver,
        app: CayuApp,
        state: Mapping[str, Any],
        *,
        repair: bool = False,
    ) -> bool:
        """Hand the pending proposals over; False when the knowledge store couldn't be read,
        which must not hold back what waits in sessions. The receiver's failures raise."""

        try:
            await _unscoped(self._hand_off_knowledge(receiver, app, state, repair=repair))
        except HumanAttentionHandoffError:
            raise
        except Exception as exc:
            _LOG.warning("Reading pending knowledge failed (%s).", type(exc).__name__)
            return False
        return True

    async def _hand_off_knowledge(
        self,
        receiver: HumanAttentionReceiver,
        app: CayuApp,
        state: Mapping[str, Any],
        *,
        repair: bool,
    ) -> None:
        """Hand the receiver every pending proposal, unless it holds this very list: of the
        store's newest change, in the same version.

        The sequence is read before the list, so a change made meanwhile has a higher one
        and is handed over by the next call. ``state`` must have been read before this: a
        store behind the receiver's list was then restored or replaced since, and one at
        the same change in another version was replaced or is reviewed under another scope.
        ``replaces`` on the first call then tells the receiver to start over. It names the
        newest sequence the receiver was sent, whole or not, as ``state`` had it: when
        another process sent a list since, this one is taken by its sequence alone.

        An app without a store says so once. Only ``repair``, which runs where the app's
        inbox is served, says so to a receiver that holds a list: another process of the
        app may have been built without the store.
        """

        from cayu.knowledge.search import encode_knowledge_list_cursor
        from cayu.sessions._inbox_item_ids import inbox_knowledge_item_id
        from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

        if state.get("knowledge") is not True:
            self._ask_knowledge_at = self._clock() + DEFAULT_RECONCILE_INTERVAL_SECONDS
            return
        self._ask_knowledge_at = 0.0
        newest = state.get("knowledge_newest")
        newest = newest if type(newest) is int else None
        # The list it holds, when that is all of the newest one.
        held = newest if state.get("knowledge_sequence") == newest else None
        store = app.knowledge_store
        if store is None:
            lists_none = held == 0 and state.get("knowledge_version") == ""
            if newest is None or (repair and not lists_none):
                await self._guarded(
                    receiver.knowledge([], sequence=0, version="", complete=True, replaces=newest)
                )
            self._knowledge_handed = 0
            return
        sequence = await store.newest_change_sequence()
        if self._knowledge_version is None or self._knowledge_version[0] != sequence:
            self._knowledge_version = (sequence, await _list_version(app, store, sequence))
        version = self._knowledge_version[1]
        if held == sequence and state.get("knowledge_version") == version:
            self._knowledge_handed = sequence
            return
        replaces = newest if newest is not None and newest >= sequence else None
        # The proposals the app's own inbox lists.
        workflow = KnowledgeReviewWorkflow(
            store,
            access_scope=app.knowledge_access_scope,
            namespace=app.knowledge_review_namespace,
            labels=app.knowledge_review_labels,
        )
        cursor: str | None = None
        while True:
            listed = await workflow.list_pending(
                cursor=cursor,
                limit=MAX_OBSERVATIONS,
                max_bytes=_KNOWLEDGE_PAGE_MAX_BYTES,
                count_total=False,
            )
            entries = [item.entry for item in listed.entries]
            more = listed.truncated and (
                listed.total_entries_known is None or listed.total_entries_known > len(entries)
            )
            following = encode_knowledge_list_cursor(entries[-1]) if entries else None
            if more and (following is None or following == cursor):
                raise RuntimeError("The knowledge store's pages did not advance.")
            entries = [entry for entry in entries if await workflow.waits_for_review(entry)]
            await self._guarded(
                receiver.knowledge(
                    [
                        {
                            "entry_id": entry.id,
                            "expires_at": None
                            if entry.expires_at is None
                            else entry.expires_at.isoformat(),
                            "item_id": inbox_knowledge_item_id(entry.id, entry.revision),
                            "proposed_at": entry.updated_at.isoformat(),
                            "revision": entry.revision,
                        }
                        for entry in entries
                    ],
                    sequence=sequence,
                    version=version,
                    complete=not more,
                    replaces=replaces,
                )
            )
            replaces = None
            if not more:
                self._knowledge_handed = sequence
                return
            cursor = following

    async def _hand_off_open_notices(
        self, receiver: HumanAttentionReceiver, app: CayuApp, state: Mapping[str, Any]
    ) -> bool:
        """Hand over the open notices to a receiver that takes them; False when only its
        first page was."""

        # Cleared first: a notice changed while these are listed is handed over again.
        self._notices_pending = False
        if state.get("notices") is not True or app.notice_store is None:
            return True
        try:
            return await self._hand_off_notices(
                receiver,
                app,
                paged=state.get("notice_pages") is True,
                detailed=state.get("notice_details") is True,
                questions=state.get("notice_questions") is True,
            )
        except BaseException:
            self._notices_pending = True
            raise

    async def _hand_off_notices(
        self,
        receiver: HumanAttentionReceiver,
        app: CayuApp,
        *,
        paged: bool,
        detailed: bool,
        questions: bool,
    ) -> bool:
        """Hand the receiver the open notices in key order; whether that was all of them.

        Paged, each call says its notices are all the open ones with a key after
        ``after`` up to its last one, or to the end when ``complete``; the last non-empty
        page carries ``complete``. Unpaged, one call holds the first page, and
        ``complete`` is true only when that is every open notice. ``detailed`` adds each
        one's role, agent, link and fields, which a receiver that doesn't know them refuses,
        and ``questions`` what it asks.
        """

        from cayu._notice_details import shown_details
        from cayu.knowledge._flag_views import PERSON_CONFIRMED_REASON
        from cayu.knowledge.flags import parse_knowledge_flag_key
        from cayu.sessions._inbox_item_ids import inbox_notice_item_id

        def handed(notice: Notice) -> bool:
            if not notice.waits_on_person:
                return False
            # A person's confirmation mark answers nothing, even if one was left open.
            parsed = parse_knowledge_flag_key(notice.key)
            return parsed is None or parsed[1] != PERSON_CONFIRMED_REASON

        def details(notice: Notice) -> dict[str, Any]:
            sent: dict[str, Any] = {}
            if detailed:
                shown = shown_details(notice, app.redact_json)
                sent = {**shown, "fields": [field.model_dump() for field in shown["fields"]]}
            if questions:
                asked = notice.question
                sent["question"] = asked and app.redact_json(asked.model_dump(mode="json"))
            return sent

        store = app.notice_store
        assert store is not None
        # Pages are made of the notices handed over, not of the store's: a call's range ends at
        # the last one it lists and the next begins there, so one left out is always inside
        # a range, where the receiver closes it.
        after: str | None = None
        waiting: list[Notice] = []
        read: str | None = None
        more = True
        while True:
            # Read past one page, so the last non-empty page can say it is the last.
            while more and len(waiting) <= MAX_OBSERVATIONS:
                listed = await store.list_notices(after=read, limit=MAX_OBSERVATIONS)
                if read is not None and listed and listed[0].key <= read:
                    raise RuntimeError("The notice store's pages did not advance by key.")
                waiting += [notice for notice in listed if handed(notice)]
                more = len(listed) == MAX_OBSERVATIONS
                read = listed[-1].key if listed else read
            page, waiting = waiting[:MAX_OBSERVATIONS], waiting[MAX_OBSERVATIONS:]
            complete = not waiting
            notices = [
                {
                    "item_id": inbox_notice_item_id(notice.key, notice.occurrence),
                    "key": notice.key,
                    "occurrence": notice.occurrence,
                    "raised_at": notice.raised_at.isoformat(),
                    "severity": notice.severity,
                    **details(notice),
                }
                for notice in page
            ]
            await self._guarded(
                receiver.notices(notices, complete=complete, paged=paged, after=after)
            )
            if complete or not paged:
                return complete
            after = page[-1].key

    async def run(self, *, interval_seconds: float | None = None) -> None:
        """Repair forever: once at start-up (enrollment backfill), then on a cadence.

        The cadence is ``interval_seconds``, else the receiver's
        ``reconcile_interval_seconds``, else 300 s, bounded to 10 s-1 h with jitter.
        Failures back off and never stop the loop. Inert when not configured.
        """

        if self._receiver is None:
            return
        failures = 0
        interval = interval_seconds or DEFAULT_RECONCILE_INTERVAL_SECONDS
        while True:
            # Before the pass, so a change made during it is handed over by another.
            self._wake.clear()
            try:
                await self.reconcile_once()
                failures = 0
                if interval_seconds is None:
                    state = await self._receiver.state()
                    advertised = state.get("reconcile_interval_seconds")
                    if isinstance(advertised, int | float) and not isinstance(advertised, bool):
                        interval = float(advertised)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                _LOG.warning(
                    "Human-attention repair pass failed (%s); retrying.", type(exc).__name__
                )
                wait = min(interval, 15.0 * 2 ** min(failures, 5))
            else:
                wait = interval
            wait = max(10.0, min(wait, 3600.0)) * random.uniform(0.9, 1.1)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=wait)


async def _unscoped(read: Coroutine[Any, Any, _T]) -> _T:
    """``read`` outside the calling session's context, whose knowledge access would narrow
    an application-wide list to what that session may see."""

    return await asyncio.create_task(read, context=Context())


async def _list_version(app: CayuApp, store: KnowledgeStore, sequence: int) -> str:
    """What tells this app's list at ``sequence`` from any other of that sequence: the
    change itself, which another store doesn't have, and the review scope it lists."""

    scope = app.knowledge_access_scope
    change = None
    if sequence:
        batch = await store.read_changes(after_sequence=sequence - 1, limit=1, access_scope=scope)
        change = next((item for item in batch.changes if item.sequence == sequence), None)
    document = [
        None if change is None else [change.id, change.committed_at.isoformat()],
        None if scope is None else scope.model_dump(mode="json"),
        app.knowledge_review_namespace,
        app.knowledge_review_labels,
        # What is listed of that scope. Changes with it, so that a receiver holding a list
        # made otherwise is handed this one.
        "waiting for review",
    ]
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def _items(response: Mapping[str, Any], key: str) -> list[Any]:
    value = response.get(key, [])
    if not isinstance(value, list):
        raise HumanAttentionHandoffError(f"The human-attention receiver's {key} is not a list.")
    return value


__all__ = [
    "DECLINED_STATUSES",
    "FOLLOW_UP_EVENTS",
    "LIFECYCLE_EVENTS",
    "METADATA_KEY",
    "PROTOCOL",
    "TOKEN_ENVIRONMENT",
    "URL_ENVIRONMENT",
    "HumanAttentionHandoff",
    "HumanAttentionHandoffError",
    "HumanAttentionHandoffSink",
    "HumanAttentionReceiver",
]
