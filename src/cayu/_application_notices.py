"""``CayuApp`` entrances for application notices (``cayu.notices``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from cayu._notice_details import redacted_details
from cayu.notices import (
    Notice,
    NoticeFieldValue,
    NoticeQuestion,
    NoticeSeverity,
    NoticeStore,
)
from cayu.runtime.application_lifecycle import _tracked_entrance

_T = TypeVar("_T")

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.work_context import AgentWorkContextStore


class NoticeEntrances:
    @property
    def notice_store(self: CayuApp) -> NoticeStore | None:
        """Where the app's notices are kept (``cayu.notices``), or ``None``."""

        return self._notice_store

    @property
    def work_context_store(self: CayuApp) -> AgentWorkContextStore | None:
        """Where recall is staged for agents (``cayu.work_context``), or ``None``. The app
        only erases in it: an erased knowledge entry takes the recall that repeats it along."""

        return self._work_context_store

    def _require_notice_store(self: CayuApp) -> NoticeStore:
        if self._notice_store is None:
            raise RuntimeError("The app has no notice_store; pass CayuApp(notice_store=...).")
        return self._notice_store

    def _notices_changed(self: CayuApp, *, settled: str | None = None) -> None:
        handoff = self._bound_attention_handoff
        if handoff is not None:
            handoff.notices_changed()
        if settled is not None and self._early_wakes is not None:
            # A call asleep on this notice may wake now (``may_wake_early``).
            self._early_wakes.notice_changed(self, settled)

    def _knowledge_decided(self: CayuApp) -> None:
        """A person decided a knowledge proposal: tell the attention receiver soon."""

        if self._bound_attention_handoff is not None:
            self._bound_attention_handoff.knowledge_decided()

    @_tracked_entrance
    async def raise_notice(
        self: CayuApp,
        key: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
        reopen: int | None = None,
        reopen_if_changed: bool = False,
        text_audience: str | None = None,
        role: str | None = None,
        agent: str | None = None,
        link: str | None = None,
        fields: Mapping[str, NoticeFieldValue] | None = None,
        question: NoticeQuestion | None = None,
    ) -> Notice:
        """Tell a person about something, with no session to pause: an inbox notice.

        Idempotent by ``key``: raising an open or acknowledged notice updates it, and
        raising a resolved one opens a new occurrence (``cayu.notices``), as does
        ``reopen`` while the notice is still that acknowledged occurrence, or
        ``reopen_if_changed=True`` when the redacted text differs from an acknowledged
        occurrence's stored text. Title and text
        pass through the app's secret redactor before the store sees them, so a cut to
        fit the record never keeps part of a secret the redactor would have hidden.

        ``role`` names who it is for, ``agent`` what it is about, ``link`` the page to deal
        with it on, and ``fields`` a few values the inbox shows (``cayu.notices``). Text in
        ``fields`` is redacted; a configured secret anywhere else in them is refused.

        ``question`` asks a person for an answer, which ``answer_notice`` records and the
        returned notice carries on a later pass (``NoticeStore.raise_notice``). A choice
        that holds a configured secret is refused.

        The notice store remembers that ``key`` was raised, across a restart when it is
        durable, so call this on every pass instead of storing that you already did.
        ``notice_store.get_notice(key)`` reads the notice and who acknowledged it.
        """

        if isinstance(question, NoticeQuestion):
            for choice in question.choices:
                if _redacted(self, choice) != choice:
                    raise ValueError("A question's choice holds a configured secret.")
        # Only when given, so a store that overrides this without it still works.
        asks: dict[str, Any] = {} if question is None else {"question": question}
        reopen_changed: dict[str, Any] = (
            {} if reopen_if_changed is False else {"reopen_if_changed": reopen_if_changed}
        )
        notice = await self._require_notice_store().raise_notice(
            key,
            _redacted(self, title),
            text=_redacted(self, text),
            severity=severity,
            reopen=reopen,
            text_audience=text_audience,
            **reopen_changed,
            **asks,
            **redacted_details(self.redact_json, role=role, agent=agent, link=link, fields=fields),
        )
        if not (reopen_if_changed and notice.status == "acknowledged"):
            self._notices_changed()
        return notice

    @_tracked_entrance
    async def resolve_notice(
        self: CayuApp, key: str, *, seen: Notice | None = None, reason: str | None = None
    ) -> Notice | None:
        """Take the notice out of the inbox; ``None`` when it was never raised. With
        ``seen``, only while it is still the notice the caller read; otherwise raises
        ``NoticeConflict`` (``NoticeStore``). This withdraws a question nobody answered;
        ``reason`` says why."""

        notice = await self._require_notice_store().resolve_notice(
            key, seen=seen, **({} if reason is None else {"reason": _redacted(self, reason)})
        )
        self._notices_changed(settled=key)
        return notice

    @_tracked_entrance
    async def acknowledge_notice(
        self: CayuApp,
        key: str,
        occurrence: int,
        *,
        by: str | None = None,
        reason: str | None = None,
    ) -> Notice:
        """Record that a person saw this occurrence of the notice (``NoticeStore``)."""

        notice = await self._require_notice_store().acknowledge_notice(
            key, occurrence, by=by, reason=_redacted(self, reason)
        )
        self._notices_changed(settled=key)
        return notice

    @_tracked_entrance
    async def answer_notice(
        self: CayuApp, key: str, occurrence: int, text: str, *, by: str | None = None
    ) -> Notice:
        """Record a person's answer to the question this occurrence of the notice asks
        (``NoticeStore``). Free text is redacted before it is stored. A call asleep on the
        notice wakes early, as for an acknowledgement."""

        notice = await self._require_notice_store().answer_notice(
            key, occurrence, _redacted(self, text), by=by
        )
        self._notices_changed(settled=key)
        return notice


def _redacted(app: CayuApp, value: _T) -> _T:
    """Whole-value redaction before any cut; the store validates what isn't text."""

    return cast("_T", app.redact_json(value)) if type(value) is str else value
