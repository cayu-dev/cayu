"""Checks an application registers to compare kept knowledge with what it rests on.

An entry says what it rests on (``basis``) and until when it holds (``valid_until``), but
nothing in the store notices when a source changes. A check is the application's own
function that looks at one exact revision and its sources and says whether it still
holds::

    from cayu.knowledge.checks import KnowledgeCheck, KnowledgeChecks, KnowledgeCheckVerdict
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence


    async def product_still_listed(subject):
        rows = [item for item in subject.validity.basis if item.kind == "catalog_row"]
        for item in rows:
            row = await catalog.get(item.reference)
            if row is None:
                return KnowledgeCheckVerdict.wrong(
                    "catalog_row_removed",
                    KnowledgeContradictionEvidence(
                        source="product-catalog", summary=f"{item.reference} is no longer listed."
                    ),
                )
        return KnowledgeCheckVerdict.still_correct()


    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="catalog-rows",
                reasons={"catalog_row_removed"},
                run=product_still_listed,
                basis_kinds={"catalog_row"},
            )
        ]
    )
    app = CayuApp(..., knowledge_checks=checks)

A verdict is one of three. Still correct records a confirmation of the revision
(``KnowledgeStore.confirm_entry``) with the time taken by the runner, never one from the
model. Wrong raises a flag on that exact revision (``cayu.knowledge.flags``) for a reason
the check owns, with the evidence as its text, so the model sees "May be out of date". A wrong verdict may
also carry the fix (``KnowledgeCorrection``); ``KnowledgeChecks(wrong=...)`` says what
becomes of it (``cayu.knowledge.corrections``). Can't
tell (also what a check that raises or times out counts as) marks the entry "Not checked"
by default; ``KnowledgeChecks(unchecked="silent")`` says nothing and
``unchecked="withhold"`` keeps the entry's text from the model.

Checks run at two moments, both off until a check is registered: at use, just before
entries reach the model (``cayu.knowledge.at_use.knowledge_use_notes``), and on a schedule
through the flag maintenance pass (:func:`knowledge_check_producer`). A revision is fresh,
and runs no check, while its latest confirmation is younger than the shortest window of
the checks that apply to it; otherwise every applicable check runs, but for one with an
open or acknowledged flag of its own on the revision, or a verdict in the same session
younger than that window. It is confirmed only when every applicable check ran then and
found it still correct.

At use the model waits for the verdicts by default. With ``while_rechecking="proceed"`` it
is shown the entry at once, marked as being rechecked, and the check finishes in the
background; its verdict is recorded the same way, for later uses to see.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import random
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.knowledge._background_checks import BackgroundRechecks, cancel_once
from cayu.knowledge._check_slots import CheckSlots
from cayu.knowledge._store_tokens import STORE_TOKENS
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDisposition,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.corrections import (
    apply_knowledge_correction,
    decide_knowledge_correction,
    knowledge_correction_applied,
    knowledge_correction_proposed,
    propose_knowledge_correction,
    repeats_own_correction,
)
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
    _active_entries,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    current_knowledge_flags,
    knowledge_flag_key,
    knowledge_flag_reason,
    raise_knowledge_flag,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KNOWLEDGE_CHECKS_CONFIRMER,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeBasisRequirement,
    KnowledgeConfirmation,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    KnowledgeValidity,
    current_knowledge_validity,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    knowledge_review_scope,
)
from cayu.notices import Notice, NoticeStore

if TYPE_CHECKING:
    from cayu.knowledge.governance import KnowledgeActivationPolicy

_LOG = logging.getLogger(__name__)

KnowledgeCheckOutcome = Literal["still_correct", "wrong", "cannot_tell"]
#: When a check runs: just before the model sees the entry, in the maintenance pass, or
#: because the application said a source the entry rests on changed.
KnowledgeCheckTrigger = Literal["at_use", "scheduled", "on_change"]
#: What the model is shown for an entry no check could judge just now.
KnowledgeUncheckedDisplay = Literal["mark", "silent", "withhold"]
#: What happens to a revision a check found wrong, beyond the flag every wrong verdict
#: raises: propose the verdict's correction for review, or withhold the revision.
#: ``"correct"`` publishes the correction as the entry's next revision at once.
KnowledgeWrongHandling = Literal["propose", "correct", "withhold"]
#: Whether the model waits for a check at use, or is shown the entry marked as being
#: rechecked and carries on while the check finishes in the background.
KnowledgeWhileRechecking = Literal["wait", "proceed"]
#: A freshness that reruns a check on every use.
EVERY_USE: Literal["every_use"] = "every_use"

#: How long a confirmation spares a revision from being rechecked, across sessions.
DEFAULT_KNOWLEDGE_CHECK_FRESHNESS = timedelta(hours=1)
#: How long the model waits, in total, for the checks on one result.
DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS = 2.0
#: How long one check may take on one revision.
DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS = 1.0
#: How many revisions are checked at once.
DEFAULT_KNOWLEDGE_CHECK_CONCURRENCY = 8
#: Most revisions one result checks; the rest are treated as not checked.
MAX_KNOWLEDGE_CHECKS_PER_USE = 100
#: Most verdicts kept per process for "already checked in this session".
MAX_REMEMBERED_SESSION_VERDICTS = 4096
#: Bounds on what a check is and says.
MAX_KNOWLEDGE_CHECK_ID_BYTES = 128
MAX_KNOWLEDGE_CHECK_TITLE_BYTES = 200
MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS = 60.0
#: Most a check's own wait at use (``at_use_wait_seconds``) may be: a wait longer than the
#: most one check may run could only be spent waiting for a slot.
MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS = MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS
#: Least time worth starting a check with; with less left it is can't tell, unstarted.
MIN_KNOWLEDGE_CHECK_SECONDS = 0.05
#: For a revision only EVERY_USE checks apply to, how long a confirmation with the same
#: fingerprints stands before passing checks record it again.
CONFIRMATION_REWRITE_SECONDS = 60.0
#: How long a check in the scheduled pass waits for a registry slot.
SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS = 60.0
#: After this long a scheduled pass starts no more entries and reports itself incomplete.
DEFAULT_KNOWLEDGE_CHECK_PASS_DEADLINE_SECONDS = 15 * 60.0
#: The title of a flag a check raises without a title of its own.
DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE = "No longer matches what it rests on"

_CHECK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*\Z")


def _bounded_text(value: object, field_name: str, max_bytes: int) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string.")
    value = require_durable_clean_nonblank(value, field_name)
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{field_name} must be at most {max_bytes} UTF-8 bytes.")
    return value


class KnowledgeBasisRefresh(BaseModel):
    """A newer fingerprint for one item the revision already rests on.

    The runner dates it when it records the confirmation; a check never says when.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    reference: str
    fingerprint: str | None = None

    @model_validator(mode="after")
    def validate_item(self) -> KnowledgeBasisRefresh:
        # The same bounds as a basis item.
        KnowledgeBasisItem(
            kind=self.kind,
            reference=self.reference,
            fingerprint=self.fingerprint,
            observed_at=datetime(2000, 1, 1, tzinfo=UTC),
        )
        return self


class KnowledgeCorrection(BaseModel):
    """What a revision a check found wrong should say instead.

    ``text`` (and ``title``, the revision's own when ``None``) is the corrected entry.
    ``basis`` is what the corrected text rests on, when the check knows it: items the
    runner dates when it writes the correction. ``None`` keeps the sources the wrong
    revision rests on without their fingerprints, as an edit of its text would
    (``validity_for_new_text``), so a check looks at each source again.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    title: str | None = None
    basis: tuple[KnowledgeBasisRefresh, ...] | None = None
    #: The recheck session whose model wrote the text, when a model did
    #: (``agent_knowledge_check``); recorded with the correction.
    session_id: str | None = None

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # The runtime's own bound on a session id.
        return _bounded_text(value, "session_id", MAX_SESSION_ID_BYTES)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if type(value) is not str:
            raise TypeError("text must be a string.")
        return require_durable_nonblank(value, "text")

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _bounded_text(value, "title", MAX_KNOWLEDGE_CHECK_TITLE_BYTES)


class KnowledgeCheckVerdict(BaseModel):
    """What one check found about one revision. Build it with the class methods."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: KnowledgeCheckOutcome
    #: Still correct: newer fingerprints for basis items the check looked at.
    refreshed: tuple[KnowledgeBasisRefresh, ...] = ()
    #: Wrong: a reason code the check owns, the outside evidence and an optional title.
    reason: str | None = None
    evidence: KnowledgeContradictionEvidence | None = None
    title: str | None = None
    #: Wrong: what the revision should say instead, when the check knows the fix.
    correction: KnowledgeCorrection | None = None

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str | None) -> str | None:
        return None if value is None else knowledge_flag_reason(value)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _bounded_text(value, "title", MAX_KNOWLEDGE_CHECK_TITLE_BYTES)

    @model_validator(mode="after")
    def validate_outcome(self) -> KnowledgeCheckVerdict:
        wrong = self.outcome == "wrong"
        if wrong != (self.reason is not None) or wrong != (self.evidence is not None):
            raise ValueError(
                "reason and evidence are required for a wrong verdict, and only there."
            )
        if self.title is not None and not wrong:
            raise ValueError("Only a wrong verdict has a title.")
        if self.correction is not None and not wrong:
            raise ValueError("Only a wrong verdict carries a correction.")
        if self.refreshed and self.outcome != "still_correct":
            raise ValueError("Only a still-correct verdict refreshes fingerprints.")
        return self

    @classmethod
    def still_correct(
        cls, refreshed: Iterable[KnowledgeBasisRefresh] = ()
    ) -> KnowledgeCheckVerdict:
        return cls(outcome="still_correct", refreshed=tuple(refreshed))

    @classmethod
    def wrong(
        cls,
        reason: str,
        evidence: KnowledgeContradictionEvidence,
        *,
        title: str | None = None,
        correction: KnowledgeCorrection | None = None,
    ) -> KnowledgeCheckVerdict:
        """``evidence`` names the source and says what it shows, without private content;
        it is the flag's text, which the inbox and the model read. ``correction`` is the
        fix, when the check knows it; what happens to it is the registry's ``wrong``."""

        return cls(
            outcome="wrong", reason=reason, evidence=evidence, title=title, correction=correction
        )

    @classmethod
    def cannot_tell(cls) -> KnowledgeCheckVerdict:
        return cls(outcome="cannot_tell")


CANNOT_TELL = KnowledgeCheckVerdict.cannot_tell()


@dataclass(frozen=True)
class KnowledgeCheckSubject:
    """What a check is given: one revision, with its basis as last confirmed."""

    entry: KnowledgeEntry
    #: ``current_knowledge_validity(entry, latest confirmation)``.
    validity: KnowledgeValidity
    trigger: KnowledgeCheckTrigger
    #: The runner's time; a still-correct verdict is recorded at it.
    checked_at: datetime

    @property
    def ref(self) -> KnowledgeRevisionRef:
        return KnowledgeRevisionRef(entry_id=self.entry.id, revision=self.entry.revision)


#: An async check: called with the subject, it returns an awaitable of the verdict.
KnowledgeCheckFunction = Callable[[KnowledgeCheckSubject], Awaitable[KnowledgeCheckVerdict]]
KnowledgeCheckFreshness = timedelta | Literal["every_use"]


#: One run of a check: the check's id, the exact revision, and the store and access scope
#: it reads and records through (``_reader_identity``).
_RunKey = tuple[str, KnowledgeRevisionRef, tuple[int, str | None]]


def _reader_identity(reader: Any) -> tuple[int, str | None] | None:
    """Which store, under which access scope, ``reader`` reads and records through, or
    ``None`` when that can't be told apart from every other reader.

    Entry ids are unique only within one store, so two readers of different stores, or of
    one store under different scopes, never share a run of a check, nor what one found.
    A reader that wraps a store says what it wraps (``knowledge_check_identity()``);
    otherwise it is the store, under its bound scope. The store is named by its token
    (``STORE_TOKENS``), never by ``id()``: a token is never reused, and stops being live
    when its store is freed, so what was remembered for one store can't be found through
    another. The scope is its full JSON, every field but the empty ones, which are their
    defaults, so two scopes with one key grant the same; anything other than a
    ``KnowledgeAccessScope`` gets no identity. A reader with none (a store that can't be
    weakly referenced, or that unknown scope) shares no run and has nothing remembered."""

    while isinstance(reader, _LimitedReader):
        reader = reader._knowledge
    identify = getattr(reader, "knowledge_check_identity", None)
    if callable(identify):
        store, scope = identify()
    else:
        bound = getattr(reader, "bound_access_scope", None)
        store, scope = reader, bound() if callable(bound) else None
    if scope is not None and type(scope) is not KnowledgeAccessScope:
        return None
    token = STORE_TOKENS.token(store)
    if token is None:
        return None
    return token, None if scope is None else scope.model_dump_json()


def _run_key(check: KnowledgeCheck, ref: KnowledgeRevisionRef, reader: Any) -> _RunKey | None:
    identity = _reader_identity(reader)
    return None if identity is None else (check.id, ref, identity)


def _token_of(key: _RunKey) -> int:
    return key[2][0]


def _nothing() -> None:
    return None


def _refuse_proceeding_withheld(
    unchecked: KnowledgeUncheckedDisplay, while_rechecking: KnowledgeWhileRechecking
) -> None:
    if unchecked == "withhold" and while_rechecking == "proceed":
        raise ValueError(
            "while_rechecking='proceed' shows an entry before any check judged it, which "
            "unchecked='withhold' refuses; choose one."
        )


def _string_set(value: object, field_name: str) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise TypeError(f"{field_name} must be a collection of strings or None.")
    items: list[str] = []
    for item in value:
        if type(item) is not str or not item.strip():
            raise ValueError(f"{field_name} must name only non-blank strings.")
        items.append(item)
    if not items:
        raise ValueError(f"{field_name} must name at least one string.")
    return frozenset(items)


def _freshness(value: object, field_name: str) -> KnowledgeCheckFreshness:
    if value == EVERY_USE:
        return EVERY_USE
    if not isinstance(value, timedelta) or value < timedelta(0):
        raise ValueError(f"{field_name} must be a non-negative timedelta or 'every_use'.")
    return value


def _while_rechecking(value: object) -> KnowledgeWhileRechecking:
    if value == "wait":
        return "wait"
    if value == "proceed":
        return "proceed"
    raise ValueError("while_rechecking must be 'wait' or 'proceed'.")


def _seconds(value: object, field_name: str, *, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{field_name} must be a number.")
    # Below the floor a check would never be started (MIN_KNOWLEDGE_CHECK_SECONDS).
    if not MIN_KNOWLEDGE_CHECK_SECONDS <= float(value) <= maximum:
        raise ValueError(
            f"{field_name} must be at least {MIN_KNOWLEDGE_CHECK_SECONDS} and at most "
            f"{maximum} seconds."
        )
    return float(value)


@dataclass(frozen=True)
class KnowledgeCheck:
    """One registered check: what it judges, the reason codes it owns, and how to run it.

    It runs only on active entries it applies to: in ``namespaces``, of ``entry_kinds``,
    resting on at least one item of ``basis_kinds`` (each ``None`` for any), and passing
    ``applies``. An entry without a basis is skipped unless ``without_basis`` is set.
    ``timeout_seconds`` and ``fresh_for`` override the registry's for this check, and so
    does ``while_rechecking``: a cheap check can keep the model waiting for its verdict
    while a slow one lets it proceed.
    ``at_use_wait_seconds`` is how long a result waits for this check at use, from when
    its checks start, in place of the registry's ``deadline_seconds`` (at most
    ``MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS``): for a check, such as an agent's, that
    takes longer than the checks a result normally waits for. It takes its slot at use
    from the share scheduled checks use, so it never holds more than that share, and
    takes none of the result's turns.
    ``title`` says in a few words what it checks; `cayu knowledge flags show` names a flag's
    check by its ``id`` and ``title``.
    ``review_corrections`` sends every correction it finds to review as a proposal,
    whatever the registry's ``wrong`` and the application's rule for new knowledge say;
    an agent check sets it unless the application lets it correct directly.

    ``run`` must be async: a coroutine function, a ``functools.partial`` of one, or an
    object with an async ``__call__``. A check that blocks wraps its blocking part itself,
    for example in ``asyncio.to_thread``; a thread blocked there can't be cancelled, so it
    runs on after the check's timeout, outside the registry's bound.
    """

    id: str
    reasons: frozenset[str]
    run: KnowledgeCheckFunction
    version: str = "1"
    basis_kinds: frozenset[str] | None = None
    entry_kinds: frozenset[str] | None = None
    namespaces: frozenset[str] | None = None
    applies: Callable[[KnowledgeCheckSubject], bool] | None = None
    without_basis: bool = False
    timeout_seconds: float | None = None
    fresh_for: KnowledgeCheckFreshness | None = None
    title: str | None = None
    review_corrections: bool = False
    while_rechecking: KnowledgeWhileRechecking | None = None
    at_use_wait_seconds: float | None = None

    def __post_init__(self) -> None:
        identity = _bounded_text(self.id, "id", MAX_KNOWLEDGE_CHECK_ID_BYTES)
        if self.title is not None:
            title = _bounded_text(self.title, "title", MAX_KNOWLEDGE_CHECK_TITLE_BYTES)
            object.__setattr__(self, "title", title)
        if _CHECK_ID.match(identity) is None:
            raise ValueError("id must be letters, digits, '_', '.', ':' and '-'.")
        _bounded_text(self.version, "version", MAX_KNOWLEDGE_CHECK_ID_BYTES)
        reasons = _string_set(self.reasons, "reasons")
        if reasons is None:
            raise ValueError("A check must own at least one reason code.")
        for reason in reasons:
            knowledge_flag_reason(reason)
        if not callable(self.run) or not _is_async(self.run):
            raise TypeError(
                "run must be an async function (or a functools.partial of one, or an object "
                "with an async __call__). Wrap blocking code yourself, for example with "
                "asyncio.to_thread; a thread blocked there can't be cancelled."
            )
        if self.applies is not None and not callable(self.applies):
            raise TypeError("applies must be callable or None.")
        if type(self.without_basis) is not bool:
            raise TypeError("without_basis must be a bool.")
        if type(self.review_corrections) is not bool:
            raise TypeError("review_corrections must be a bool.")
        object.__setattr__(self, "reasons", reasons)
        for name in ("basis_kinds", "entry_kinds", "namespaces"):
            object.__setattr__(self, name, _string_set(getattr(self, name), name))
        if self.timeout_seconds is not None:
            object.__setattr__(
                self,
                "timeout_seconds",
                _seconds(
                    self.timeout_seconds,
                    "timeout_seconds",
                    maximum=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
                ),
            )
        if self.fresh_for is not None:
            object.__setattr__(self, "fresh_for", _freshness(self.fresh_for, "fresh_for"))
        if self.while_rechecking is not None:
            _while_rechecking(self.while_rechecking)
        if self.at_use_wait_seconds is not None:
            object.__setattr__(
                self,
                "at_use_wait_seconds",
                _seconds(
                    self.at_use_wait_seconds,
                    "at_use_wait_seconds",
                    maximum=MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS,
                ),
            )

    def _may_apply(self, entry: KnowledgeEntry) -> bool:
        """Whether the entry's own fields admit it, before its confirmation is read."""

        if self.namespaces is not None and entry.namespace not in self.namespaces:
            return False
        if self.entry_kinds is not None and entry.kind not in self.entry_kinds:
            return False
        if not entry.basis:
            return self.without_basis
        return self.basis_kinds is None or any(
            item.kind in self.basis_kinds for item in entry.basis
        )

    def applies_to(
        self, subject: KnowledgeCheckSubject, *, any_status: bool = False
    ) -> bool | None:
        """Whether this check judges ``subject``; ``None`` when ``applies`` failed, which
        the runner treats as can't tell rather than as no. Only active entries are judged,
        unless ``any_status`` (an older revision, whose status is its own)."""

        if not self._may_apply(subject.entry):
            return False
        if not any_status and subject.entry.status is not KnowledgeStatus.ACTIVE:
            return False
        if self.applies is None:
            return True
        try:
            return self.applies(subject) is True
        except Exception:
            _LOG.exception("Knowledge check %r failed to say whether it applies.", self.id)
            return None


def _new_knowledge_rule(
    governance: object, activation_policy: object
) -> tuple[KnowledgeGovernanceConfig | None, KnowledgeActivationPolicy | None]:
    """The application's rule for new knowledge, checked as a knowledge tool checks it."""

    if governance is None:
        if activation_policy is not None:
            raise ValueError("activation_policy needs the governance it belongs to.")
        return None, None
    if type(governance) is not KnowledgeGovernanceConfig:
        raise TypeError("governance must be a KnowledgeGovernanceConfig or None.")
    if activation_policy is not None and not callable(
        getattr(activation_policy, "decide_activation", None)
    ):
        raise TypeError("activation_policy must implement `decide_activation`.")
    if governance.mode is KnowledgeGovernanceMode.REVIEWED:
        if activation_policy is not None:
            raise ValueError("Reviewed governance cannot configure an activation policy.")
    elif activation_policy is None:
        raise ValueError("Automatic and autonomous governance require activation_policy.")
    return governance, cast("KnowledgeActivationPolicy | None", activation_policy)


class KnowledgeChecks:
    """The checks an application registers, and how and when they run.

    ``at_use`` runs them just before entries reach the model; turn it off to keep only the
    scheduled pass. ``unchecked`` is what the model sees for an entry no check could judge
    just now: ``"mark"`` (a "Not checked" line), ``"silent"`` or ``"withhold"`` (the entry is
    listed without its text). ``fresh_for`` is how long a confirmation spares a revision
    from being rechecked across sessions (``"every_use"`` to always recheck);
    ``deadline_seconds`` bounds the wait for one result, ``check_timeout_seconds`` one check
    on one revision, and ``max_concurrency`` the checks this registry runs at once in the
    whole process (beyond it a check waits for a slot until its deadline). ``exempt_kinds``
    and ``exempt`` keep entries out of every check on every trigger, and
    ``exempt_at_use`` only at use (:meth:`is_exempt`). ``clock`` is the runner's time, which
    confirmations are recorded at. :meth:`close` stops new checks; ``CayuApp.aclose`` calls
    it for a registry the app created.

    ``wrong`` is what happens to a revision a check found wrong, beside its flag:
    ``"propose"`` (the default) writes a verdict's correction as a proposal for review
    (``cayu.knowledge.corrections``) and, while it waits, shows the model the proposed
    text in place of the revision's, marked as unreviewed; a verdict without a correction
    only raises its flag. ``"withhold"`` writes no correction and lists the revision
    without its text until its flag is settled.

    ``"correct"`` publishes a verdict's correction at once as the entry's next revision,
    in the check's name (``cayu.knowledge.corrections.apply_knowledge_correction``), and
    the model is shown the corrected text in place of the old revision's. ``"propose"``
    does the same where the application's rule for new knowledge would keep it without
    review: ``governance`` and ``activation_policy`` are that rule, the ones the
    application gives its knowledge tools (``RememberKnowledgePolicy.governance``). With
    none given, or reviewed governance, every correction waits for a person; otherwise
    the policy decides each one, and a correction it rejects is not written. Either way a
    correction is proposed instead when its check reviews its corrections
    (``KnowledgeCheck.review_corrections``), when it would replace a revision the same
    check's correction published with nothing it rests on changed since, and while a
    proposal for that revision and reason is known (waiting, kept or dropped).
    ``while_rechecking`` is what the model does while a check runs at use: ``"wait"`` (the
    default) for the verdict, within ``deadline_seconds``; ``"proceed"`` sees the entry at
    once, marked as being rechecked, while the check finishes in the background and its
    verdict is recorded for later uses. A check's own ``while_rechecking`` overrides it.
    Proceeding shows an entry no check has judged yet, so it is refused together with
    ``unchecked="withhold"``.
    """

    def __init__(
        self,
        checks: Iterable[KnowledgeCheck] = (),
        *,
        at_use: bool = True,
        unchecked: KnowledgeUncheckedDisplay = "mark",
        wrong: KnowledgeWrongHandling = "propose",
        while_rechecking: KnowledgeWhileRechecking = "wait",
        fresh_for: KnowledgeCheckFreshness = DEFAULT_KNOWLEDGE_CHECK_FRESHNESS,
        deadline_seconds: float = DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS,
        check_timeout_seconds: float = DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
        max_concurrency: int = DEFAULT_KNOWLEDGE_CHECK_CONCURRENCY,
        exempt_kinds: Iterable[str] = (),
        exempt: Callable[[KnowledgeEntry], bool] | None = None,
        exempt_at_use: Callable[[KnowledgeEntry], bool] | None = None,
        clock: Callable[[], datetime] | None = None,
        governance: KnowledgeGovernanceConfig | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
    ) -> None:
        if type(at_use) is not bool:
            raise TypeError("at_use must be a bool.")
        if unchecked not in ("mark", "silent", "withhold"):
            raise ValueError("unchecked must be 'mark', 'silent' or 'withhold'.")
        if wrong not in ("propose", "correct", "withhold"):
            raise ValueError("wrong must be 'propose', 'correct' or 'withhold'.")
        self.governance, self.activation_policy = _new_knowledge_rule(governance, activation_policy)
        if type(max_concurrency) is not int or not 1 <= max_concurrency <= 64:
            raise ValueError("max_concurrency must be an int between 1 and 64.")
        if exempt is not None and not callable(exempt):
            raise TypeError("exempt must be callable or None.")
        if exempt_at_use is not None and not callable(exempt_at_use):
            raise TypeError("exempt_at_use must be callable or None.")
        if isinstance(exempt_kinds, str | bytes):
            raise TypeError("exempt_kinds must be a collection of kinds, not one string.")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable or None.")
        self.at_use = at_use
        self.unchecked: KnowledgeUncheckedDisplay = unchecked
        self.wrong: KnowledgeWrongHandling = wrong
        self.while_rechecking = _while_rechecking(while_rechecking)
        _refuse_proceeding_withheld(unchecked, self.while_rechecking)
        self.fresh_for = _freshness(fresh_for, "fresh_for")
        self.deadline_seconds = _seconds(
            deadline_seconds, "deadline_seconds", maximum=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS
        )
        self.check_timeout_seconds = _seconds(
            check_timeout_seconds,
            "check_timeout_seconds",
            maximum=MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
        )
        self.max_concurrency = max_concurrency
        # Kinds are named and checked as a store's basis requirement names them, so one
        # tuple can be given to both.
        kinds = KnowledgeBasisRequirement(exempt_kinds=tuple(exempt_kinds)).exempt_kinds
        self.exempt_kinds = frozenset(kinds) or None
        self._exempt = exempt
        self._exempt_at_use = exempt_at_use
        self._clock = clock
        self._checks: dict[str, KnowledgeCheck] = {}
        self._owners: dict[str, str] = {}
        # By session and run (``_run_key``): a session's verdict on an entry of one store
        # says nothing about the entry with the same id in another.
        self._session_verdicts: OrderedDict[tuple[str, _RunKey], _Remembered] = OrderedDict()
        # The store-token generation this registry last purged its memories at.
        self._purged_at = STORE_TOKENS.generation
        self._slots = CheckSlots(max_concurrency)
        # Scheduled checks take a slot of these first, then a shared one, so with two or
        # more slots at most half ever run scheduled work and checks at use find room. With
        # one slot the scheduled share is that slot, shared with checks at use.
        self._scheduled_slots = CheckSlots(max(1, max_concurrency // 2))
        # Checks running now, by check, exact revision and the store and scope they read
        # through (``_run_key``), whoever waits for them; a check that proceeds starts no
        # second run beside one of these.
        self._flight_lock = threading.Lock()
        self._in_flight: Counter[_RunKey] = Counter()
        self._rechecks = BackgroundRechecks()
        # Wrong verdicts of rechecks left running, by the same key, for a binding with no
        # notice store to keep their flags in; bounded like the session verdicts.
        self._background_wrong: OrderedDict[_RunKey, _Remembered] = OrderedDict()
        for check in checks:
            self.register(check)

    def register(self, check: KnowledgeCheck) -> KnowledgeCheck:
        """Add ``check``. Ids are unique, and each reason code belongs to one check."""

        if not isinstance(check, KnowledgeCheck):
            raise TypeError("check must be a KnowledgeCheck.")
        if check.id in self._checks:
            raise ValueError(f"A check with id {check.id!r} is already registered.")
        if check.while_rechecking is not None:
            _refuse_proceeding_withheld(self.unchecked, check.while_rechecking)
        for reason in check.reasons:
            if reason in self._owners:
                raise ValueError(
                    f"Reason {reason!r} belongs to both {self._owners[reason]!r} and {check.id!r}."
                )
        self._checks[check.id] = check
        for reason in check.reasons:
            self._owners[reason] = check.id
        return check

    @property
    def checks(self) -> tuple[KnowledgeCheck, ...]:
        return tuple(self._checks.values())

    @property
    def reasons(self) -> frozenset[str]:
        """Every reason code the registered checks own."""

        return frozenset(self._owners)

    def check_for_reason(self, reason: str) -> KnowledgeCheck | None:
        """The check that owns ``reason``: which check raised a flag with that reason."""

        owner = self._owners.get(reason)
        return None if owner is None else self._checks[owner]

    def now(self) -> datetime:
        return datetime.now(UTC) if self._clock is None else self._clock()

    def is_exempt(
        self, entry: KnowledgeEntry, trigger: KnowledgeCheckTrigger | None = None
    ) -> bool:
        """Whether no check runs on ``entry`` on ``trigger``; with ``None``, on any trigger.

        An entry of an ``exempt_kinds`` kind, or one ``exempt`` says yes to, is exempt on
        every trigger; one ``exempt_at_use`` says yes to, only at use. A predicate that
        raises counts as no, so the entry is checked: an exemption is never assumed.
        """

        if self.exempt_kinds is not None and entry.kind in self.exempt_kinds:
            return True
        rules = [self._exempt]
        if trigger == "at_use":
            rules.append(self._exempt_at_use)
        for rule in rules:
            if rule is None:
                continue
            try:
                if rule(entry) is True:
                    return True
            except Exception:
                _LOG.exception("A knowledge check exemption failed on %r; checking it.", entry.id)
        return False

    def _fresh_for(self, check: KnowledgeCheck) -> KnowledgeCheckFreshness:
        return self.fresh_for if check.fresh_for is None else check.fresh_for

    def _timeout(self, check: KnowledgeCheck) -> float:
        return (
            self.check_timeout_seconds if check.timeout_seconds is None else check.timeout_seconds
        )

    def _proceeds(self, check: KnowledgeCheck) -> bool:
        setting = (
            self.while_rechecking if check.while_rechecking is None else check.while_rechecking
        )
        if setting != "proceed":
            return False
        # Imported here: the agent checks build on this module. An agent's recheck that
        # doesn't run at use answers "can't tell" at once, so nothing would run on in the
        # background: the use takes that answer, and the entry is "Not checked".
        from cayu.knowledge.agent_checks import AgentRecheck

        return not (isinstance(check.run, AgentRecheck) and check.run.at_use is None)

    def _fly(self, key: _RunKey | None) -> Callable[[], None]:
        """Count a run of a check on a revision as in flight until the returned function
        is called, which every caller does exactly once. The key's store is held by the
        run's reader until then. A run with no key counts nowhere."""

        if key is None:
            return _nothing
        with self._flight_lock:
            self._in_flight[key] += 1
        return functools.partial(self._land, key)

    def _claim(self, key: _RunKey | None) -> Callable[[], None] | None:
        """Like :meth:`_fly`, but ``None`` when a run of that check on that revision is in
        flight already. A run with no key is never found in flight."""

        if key is None:
            return _nothing
        with self._flight_lock:
            if self._in_flight[key]:
                return None
            self._in_flight[key] += 1
        return functools.partial(self._land, key)

    def _land(self, key: _RunKey) -> None:
        with self._flight_lock:
            self._in_flight[key] -= 1
            if not self._in_flight[key]:
                del self._in_flight[key]

    def _purge_freed(self) -> None:
        """Forget what was remembered for stores freed since the last look."""

        generation = STORE_TOKENS.generation
        if generation == self._purged_at:
            return
        self._purged_at = generation
        for key in [key for key in self._background_wrong if not STORE_TOKENS.live(_token_of(key))]:
            del self._background_wrong[key]
        for session_key in [
            key for key in self._session_verdicts if not STORE_TOKENS.live(_token_of(key[1]))
        ]:
            del self._session_verdicts[session_key]

    def _kept_wrong(self, key: _RunKey | None) -> _Remembered | None:
        self._purge_freed()
        if key is None:
            return None
        found = self._background_wrong.get(key)
        if found is not None:
            self._background_wrong.move_to_end(key)
        return found

    def _keep_wrong(self, key: _RunKey | None, wrong: _Remembered | None) -> None:
        """Keep a background recheck's wrong verdict, or forget it (``None``)."""

        self._purge_freed()
        if key is None:
            return
        if wrong is None:
            self._background_wrong.pop(key, None)
            return
        self._background_wrong[key] = wrong
        self._background_wrong.move_to_end(key)
        while len(self._background_wrong) > MAX_REMEMBERED_SESSION_VERDICTS:
            self._background_wrong.popitem(last=False)

    def close(self) -> None:
        """Run no more checks: each is can't tell from now on, and rechecks left running
        after a use are cancelled, recording nothing. ``CayuApp.aclose`` calls this for a
        registry the app created, never for one it was given."""

        self._slots.close()
        self._scheduled_slots.close()
        self._rechecks.seal()
        self._rechecks.cancel()

    def health(self) -> KnowledgeCheckHealth:
        """How many checks run now (and how many of those are scheduled), how many callers
        wait for a slot, how many rechecks run on after the use that started them, and
        the bounds."""

        return KnowledgeCheckHealth(
            running=self._slots.held,
            scheduled_running=self._scheduled_slots.held,
            waiting=self._slots.waiting + self._scheduled_slots.waiting,
            max_concurrency=self._slots.limit,
            max_scheduled=self._scheduled_slots.limit,
            closed=self._slots.closed,
            rechecking=self._rechecks.pending,
        )

    def _windowed(self, checks: Iterable[KnowledgeCheck]) -> list[KnowledgeCheck]:
        return [check for check in checks if self._fresh_for(check) != EVERY_USE]

    def _window(self, applicable: Iterable[KnowledgeCheck]) -> timedelta | None:
        """How long a revision these checks apply to stays fresh: the shortest window
        among those that have one (``EVERY_USE`` checks run each time on their own), or
        ``None`` when none has one."""

        shortest: timedelta | None = None
        for check in self._windowed(applicable):
            window = self._fresh_for(check)
            assert isinstance(window, timedelta)
            shortest = window if shortest is None else min(shortest, window)
        return shortest

    @staticmethod
    def _within(at: datetime | None, window: timedelta | None, now: datetime) -> bool:
        if at is None or window is None:
            return False
        # A time a little ahead of this clock counts as now, never as later.
        return now - min(at, now) < window

    def _remembered(
        self,
        session_id: str | None,
        check: KnowledgeCheck,
        ref: KnowledgeRevisionRef,
        window: timedelta | None,
        now: datetime,
        *,
        reader: Any,
    ) -> _Remembered | None:
        """This session's verdict, while it is younger than the revision's window."""

        self._purge_freed()
        run = _run_key(check, ref, reader)
        if session_id is None or window is None or run is None:
            return None
        key = (session_id, run)
        found = self._session_verdicts.get(key)
        if found is None:
            return None
        if not self._within(found.at, window, now):
            del self._session_verdicts[key]
            return None
        self._session_verdicts.move_to_end(key)
        return found

    def _remember(
        self,
        session_id: str | None,
        check: KnowledgeCheck,
        ref: KnowledgeRevisionRef,
        remembered: _Remembered,
        *,
        reader: Any,
    ) -> None:
        self._purge_freed()
        run = _run_key(check, ref, reader)
        if session_id is None or self._fresh_for(check) == EVERY_USE or run is None:
            return
        key = (session_id, run)
        self._session_verdicts[key] = remembered
        self._session_verdicts.move_to_end(key)
        while len(self._session_verdicts) > MAX_REMEMBERED_SESSION_VERDICTS:
            self._session_verdicts.popitem(last=False)


@dataclass(frozen=True)
class KnowledgeCheckHealth:
    """A registry's checks right now, for health reporting. ``running`` includes checks
    whose result stopped waiting for them but that haven't ended yet (one that ignores
    cancellation keeps its slot until it does)."""

    running: int
    scheduled_running: int
    waiting: int
    max_concurrency: int
    max_scheduled: int
    closed: bool
    #: Rechecks still running after the use that started them proceeded without them;
    #: their checks are also in ``running``.
    rechecking: int


@dataclass(frozen=True)
class _Remembered:
    #: When the check gave the verdict.
    at: datetime
    #: The flag a wrong verdict raised (or would have, without a notice store).
    flag: KnowledgeFlag | None = None


# ---------------------------------------------------------------------------
# Binding for the at-use trigger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KnowledgeCheckBinding:
    """What the at-use trigger needs besides the reader: the checks, where flags are kept
    (``notices``) and what raises them (``writer``, such as the ``CayuApp``, so the
    human-attention handoff hears of them; the notice store when ``None``)."""

    checks: KnowledgeChecks
    notices: NoticeStore | None = None
    writer: NoticeWriter | None = None
    #: Whether a wrong verdict is shown as a flag; ``CayuApp(show_knowledge_flags=False)``
    #: turns it off. The flag is still raised for the inbox either way.
    show_flags: bool = True
    #: The rechecks this binding left running after a use (``while_rechecking="proceed"``),
    #: so whoever made it can stop them: ``CayuApp.aclose`` drains the app's.
    rechecks: BackgroundRechecks = field(
        default_factory=BackgroundRechecks, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.checks, KnowledgeChecks):
            raise TypeError("checks must be KnowledgeChecks.")
        if self.notices is not None and not isinstance(self.notices, NoticeStore):
            raise TypeError("notices must be a NoticeStore or None.")

    @property
    def active(self) -> bool:
        """Whether entries are checked at use: the trigger is on and a check is registered."""

        return self.checks.at_use and bool(self.checks._checks)


_BINDING: ContextVar[KnowledgeCheckBinding | None] = ContextVar(
    "cayu_knowledge_check_binding", default=None
)


@contextmanager
def knowledge_checks_scope(
    checks: KnowledgeChecks | KnowledgeCheckBinding | None,
    *,
    notices: NoticeStore | None = None,
    writer: NoticeWriter | None = None,
) -> Iterator[None]:
    """Check entries shown in this context with ``checks`` before the model sees them.

    The runtime binds the application's checks while tools run and context is built; use
    this to do the same without ``CayuApp``. ``None`` binds nothing.
    """

    binding: KnowledgeCheckBinding | None
    if checks is None or isinstance(checks, KnowledgeCheckBinding):
        binding = checks
    else:
        binding = KnowledgeCheckBinding(checks, notices=notices, writer=writer)
    token = _BINDING.set(binding)
    try:
        yield
    finally:
        _BINDING.reset(token)


def current_knowledge_checks() -> KnowledgeCheckBinding | None:
    """The checks bound by :func:`knowledge_checks_scope`, if any."""

    return _BINDING.get()


@dataclass(frozen=True)
class KnowledgeReader:
    """The session knowledge is about to be shown to, for a check that charges a recheck
    to it (``agent_knowledge_check(at_use="session")``). Plain checks never read it.

    ``causal_budget_id`` and ``budget_limits`` are what that session's subagents are
    charged to and inherit: its causal budget, and its own run's limits with
    ``scope="causal"`` on that budget. ``rechecking`` says the session is itself a
    knowledge recheck, which starts no other.
    """

    session_id: str
    causal_budget_id: str
    budget_limits: tuple[Any, ...] = ()
    rechecking: bool = False


_READER: ContextVar[KnowledgeReader | None] = ContextVar("cayu_knowledge_reader", default=None)


def knowledge_reader_for(session: Any, budget_limits: Iterable[Any]) -> KnowledgeReader:
    """The reader for ``session``, whose run carries ``budget_limits``."""

    from cayu.budgets.base import inherited_causal_budget_limits
    from cayu.knowledge._recheck_caps import KNOWLEDGE_RECHECK_METADATA_KEY

    return KnowledgeReader(
        session_id=session.id,
        causal_budget_id=session.causal_budget_id,
        budget_limits=inherited_causal_budget_limits(budget_limits, session.causal_budget_id),
        rechecking=isinstance(session.metadata.get(KNOWLEDGE_RECHECK_METADATA_KEY), dict),
    )


@contextmanager
def knowledge_reader_scope(reader: KnowledgeReader | None) -> Iterator[None]:
    """Make ``reader`` the session knowledge shown in this context is shown to. The
    runtime binds it while tools run and context is built."""

    token = _READER.set(reader)
    try:
        yield
    finally:
        _READER.reset(token)


def current_knowledge_reader() -> KnowledgeReader | None:
    """The reader bound by :func:`knowledge_reader_scope`, if any."""

    return _READER.get()


class _ScopedReader:
    """A knowledge store's reads and confirmations under one access scope."""

    def __init__(self, store: Any, access_scope: KnowledgeAccessScope | None) -> None:
        self._store = store
        self._scope = access_scope

    def knowledge_check_identity(self) -> tuple[Any, KnowledgeAccessScope | None]:
        if self._scope is not None:
            return self._store, self._scope
        bound = getattr(self._store, "bound_access_scope", None)
        return self._store, bound() if callable(bound) else None

    async def get_entry(self, entry_id: str, *, revision: int | None = None) -> Any:
        return await self._store.get_entry(entry_id, revision=revision, access_scope=self._scope)

    async def read_confirmation(self, entry_id: str, *, revision: int | None = None) -> Any:
        read = getattr(self._store, "read_confirmation", None)
        if not callable(read):
            return None
        return await read(entry_id, revision=revision, access_scope=self._scope)

    async def confirm_entry(self, entry_id: str, **kwargs: Any) -> Any:
        confirm = getattr(self._store, "confirm_entry", None)
        if not callable(confirm):
            raise NotImplementedError("This knowledge store doesn't record confirmations.")
        return await confirm(entry_id, access_scope=self._scope, **kwargs)

    async def create_entry(self, entry: Any, chunks: Any = None) -> Any:
        return await self._store.create_entry(entry, chunks, access_scope=self._scope)

    async def append_entry_revision(
        self, entry: Any, chunks: Any = None, *, expected_revision: int, **_: Any
    ) -> Any:
        # Only a correction a knowledge check publishes is written this way, in this scope.
        return await self._store.append_entry_revision(
            entry, chunks, expected_revision=expected_revision, access_scope=self._scope
        )

    def bound_access_scope(self) -> KnowledgeAccessScope | None:
        if self._scope is not None:
            return self._scope
        bound = getattr(self._store, "bound_access_scope", None)
        return bound() if callable(bound) else None

    async def get_review_entry(self, entry_id: str) -> Any:
        """``entry_id`` read as a reviewer of this scope reads it (``knowledge_review_scope``:
        the scope plus its archived entries), for whether a person dropped a correction."""

        scope = self.bound_access_scope()
        if scope is None:
            return None
        return await self._store.get_entry(entry_id, access_scope=knowledge_review_scope(scope))


class _LimitedReader:
    """A reader whose store calls take turns through ``limit``, so a result makes only a
    few at once while its checks run outside it."""

    def __init__(self, knowledge: Any, limit: asyncio.Semaphore) -> None:
        self._knowledge = knowledge
        self._limit = limit

    async def get_entry(self, entry_id: str, **kwargs: Any) -> Any:
        async with self._limit:
            return await self._knowledge.get_entry(entry_id, **kwargs)

    async def read_confirmation(self, entry_id: str, **kwargs: Any) -> Any:
        read = getattr(self._knowledge, "read_confirmation", None)
        if not callable(read):
            return None
        async with self._limit:
            return await read(entry_id, **kwargs)

    async def confirm_entry(self, entry_id: str, **kwargs: Any) -> Any:
        confirm = getattr(self._knowledge, "confirm_entry", None)
        if not callable(confirm):
            raise NotImplementedError("This knowledge store doesn't record confirmations.")
        async with self._limit:
            return await confirm(entry_id, **kwargs)

    async def create_entry(self, entry: Any, chunks: Any = None) -> Any:
        async with self._limit:
            return await self._knowledge.create_entry(entry, chunks)

    async def append_entry_revision(
        self, entry: Any, chunks: Any = None, *, expected_revision: int, **_: Any
    ) -> Any:
        async with self._limit:
            return await self._knowledge.append_entry_revision(
                entry, chunks, expected_revision=expected_revision
            )

    def bound_access_scope(self) -> Any:
        bound = getattr(self._knowledge, "bound_access_scope", None)
        return bound() if callable(bound) else None

    async def get_review_entry(self, entry_id: str) -> Any:
        read = getattr(self._knowledge, "get_review_entry", None)
        if not callable(read):
            return None
        async with self._limit:
            return await read(entry_id)


def scoped_knowledge_reader(store: Any, access_scope: KnowledgeAccessScope | None) -> Any:
    """``store``'s reads and confirmations made with ``access_scope``, for the checks run
    on what a read under that scope is about to show."""

    return _ScopedReader(store, access_scope)


# ---------------------------------------------------------------------------
# Running checks
# ---------------------------------------------------------------------------


def _is_async(function: Any) -> bool:
    while isinstance(function, functools.partial):
        function = function.func
    return inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
        type(function).__call__
    )


async def _call(check: KnowledgeCheck, subject: KnowledgeCheckSubject) -> Any:
    result = check.run(subject)
    if inspect.isawaitable(result):
        result = await result
    return result


def _finished(
    checks: KnowledgeChecks, check_id: str, scheduled: bool, task: asyncio.Task[Any]
) -> None:
    """A check's task ended, however late: give its slots back and consume its outcome. A
    check its result had stopped waiting for that then failed is logged, as nothing else
    will see it."""

    checks._slots.release()
    if scheduled:
        checks._scheduled_slots.release()
    if task.cancelled():
        return
    error = task.exception()
    if error is not None and task in _ABANDONED:
        _LOG.warning(
            "Knowledge check %r failed after its result stopped waiting: %s",
            check_id,
            type(error).__name__,
        )


async def _run_check(
    checks: KnowledgeChecks,
    check: KnowledgeCheck,
    subject: KnowledgeCheckSubject,
    *,
    reader: Any,
    deadline: float | None = None,
    wait_until: float | None = None,
) -> KnowledgeCheckVerdict:
    """``check``'s verdict on ``subject``; can't tell, logged, when it gets no slot in
    time, fails, times out, returns something else or names a reason it doesn't own.

    At use (``deadline`` given, loop time) it waits for a registry slot until the
    deadline. Scheduled (no ``deadline``) it first takes one of the scheduled slots, at
    most half of all, then a shared one, waiting at most
    ``SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS`` and never past ``wait_until``. Its own
    timeout starts once it holds the slot, cut at use to what is left before
    ``deadline``; with less than ``MIN_KNOWLEDGE_CHECK_SECONDS`` left then, the slots go
    back and it isn't started. It runs as a task that holds its slots until it ends. When
    its time is up the task is cancelled and not waited for: the slots come back when it
    ends, so a check that ignores cancellation keeps them, and shows in
    ``health().running``, until it does.

    At use, a check with its own ``at_use_wait_seconds`` has that long from when the
    result's checks started in place of the registry's ``deadline_seconds``, and takes
    a scheduled slot first, as scheduled work does, so checks that take that long hold
    at most the scheduled share and the other checks at use find room.
    """

    loop = asyncio.get_running_loop()
    scheduled = deadline is None
    if deadline is not None and check.at_use_wait_seconds is not None:
        deadline += check.at_use_wait_seconds - checks.deadline_seconds
    # Scheduled work, and checks allowed to wait longer at use, share the scheduled slots.
    share = scheduled or check.at_use_wait_seconds is not None
    until = loop.time() + SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS if scheduled else deadline
    assert until is not None
    if wait_until is not None:
        until = min(until, wait_until)
    got = await _take_slots(checks, share, until)
    if not got:
        _LOG.warning(
            "Knowledge check %r got no slot before its deadline on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
        )
        return CANNOT_TELL
    budget = checks._timeout(check)
    if deadline is not None:
        budget = min(budget, deadline - loop.time())
    if budget < MIN_KNOWLEDGE_CHECK_SECONDS:
        _give_slots(checks, share)
        _LOG.warning(
            "Knowledge check %r got a slot too late to run before its deadline on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
        )
        return CANNOT_TELL
    task = _launch(checks, check, subject, share)
    landed = checks._fly(_run_key(check, subject.ref, reader))
    try:
        return await _verdict(check, subject, task, loop.time() + budget)
    finally:
        landed()


def _launch(
    checks: KnowledgeChecks,
    check: KnowledgeCheck,
    subject: KnowledgeCheckSubject,
    scheduled: bool,
) -> asyncio.Task[Any]:
    """Start ``check`` on ``subject`` as a task that holds the slots already taken for it
    until it ends."""

    task = asyncio.get_running_loop().create_task(_call(check, subject))
    task.add_done_callback(functools.partial(_finished, checks, check.id, scheduled))
    return task


def _abandon(task: asyncio.Task[Any]) -> None:
    cancel_once(task)
    _ABANDONED.add(task)
    task.add_done_callback(_ABANDONED.discard)


async def _verdict(
    check: KnowledgeCheck, subject: KnowledgeCheckSubject, task: asyncio.Task[Any], ends: float
) -> KnowledgeCheckVerdict:
    """The verdict of ``check``'s ``task`` by ``ends`` (loop time); can't tell, logged,
    when it times out, fails, returns something else or names a reason it doesn't own.
    The task is cancelled and not waited for once its time is up."""

    loop = asyncio.get_running_loop()
    try:
        done, _ = await asyncio.wait({task}, timeout=ends - loop.time())
    except asyncio.CancelledError:
        _abandon(task)
        raise
    if not done:
        _abandon(task)
        _LOG.warning(
            "Knowledge check %r timed out while running on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
        )
        return CANNOT_TELL
    if task.cancelled() or task.exception() is not None:
        _LOG.error(
            "Knowledge check %r failed on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
            exc_info=None if task.cancelled() else task.exception(),
        )
        return CANNOT_TELL
    verdict = task.result()
    if not isinstance(verdict, KnowledgeCheckVerdict):
        _LOG.error(
            "Knowledge check %r returned %s, not a verdict.", check.id, type(verdict).__name__
        )
        return CANNOT_TELL
    if verdict.outcome == "wrong" and verdict.reason not in check.reasons:
        _LOG.error("Knowledge check %r found reason %r it doesn't own.", check.id, verdict.reason)
        return CANNOT_TELL
    return verdict


async def _take_slots(checks: KnowledgeChecks, scheduled: bool, until: float) -> bool:
    """Take a shared slot, and first a scheduled one for scheduled work, waiting no later
    than ``until`` (loop time). Always in that order, and a scheduled slot taken is given
    back on every path that ends without both."""

    loop = asyncio.get_running_loop()

    def left() -> float:
        return until - loop.time()

    if left() < MIN_KNOWLEDGE_CHECK_SECONDS:
        return False
    if not scheduled:
        return await checks._slots.acquire(left())
    if not await checks._scheduled_slots.acquire(left()):
        return False
    try:
        if await checks._slots.acquire(left()):
            return True
    except BaseException:
        checks._scheduled_slots.release()
        raise
    checks._scheduled_slots.release()
    return False


def _give_slots(checks: KnowledgeChecks, scheduled: bool) -> None:
    checks._slots.release()
    if scheduled:
        checks._scheduled_slots.release()


async def _run_checks(
    checks: KnowledgeChecks,
    to_run: Sequence[KnowledgeCheck],
    subject: KnowledgeCheckSubject,
    *,
    reader: Any,
    deadline: float | None = None,
    wait_until: float | None = None,
    turns: asyncio.Semaphore | None = None,
) -> list[KnowledgeCheckVerdict]:
    """Run ``to_run`` on ``subject`` together. ``turns`` is the result's or pass's own cap
    on its checks waiting for or holding a slot, taken around each check run only, so at
    most that many of them wait on the shared slots at once. ``reader`` is what the
    caller reads and records through, which says which runs are the same work.

    At use, a check with its own ``at_use_wait_seconds`` takes no turn: the scheduled
    slots bound how many of those run, and their waiters hold nothing, so they never use
    up the turns the result's other checks need. Their number is bounded by the
    revisions one result checks (``MAX_KNOWLEDGE_CHECKS_PER_USE``) times such checks."""

    async def one(check: KnowledgeCheck) -> KnowledgeCheckVerdict:
        if turns is None or (deadline is not None and check.at_use_wait_seconds is not None):
            return await _run_check(
                checks, check, subject, reader=reader, deadline=deadline, wait_until=wait_until
            )
        async with turns:
            return await _run_check(
                checks, check, subject, reader=reader, deadline=deadline, wait_until=wait_until
            )

    return list(await asyncio.gather(*(one(check) for check in to_run)))


def _partition(
    checks: KnowledgeChecks, subject: KnowledgeCheckSubject
) -> tuple[list[KnowledgeCheck], list[KnowledgeCheck]]:
    """The checks that apply to ``subject``, and those whose ``applies`` failed."""

    applicable: list[KnowledgeCheck] = []
    failed: list[KnowledgeCheck] = []
    for check in checks.checks:
        verdict = check.applies_to(subject)
        if verdict is None:
            failed.append(check)
        elif verdict:
            applicable.append(check)
    return applicable, failed


def _finding(
    check: KnowledgeCheck, ref: KnowledgeRevisionRef, verdict: KnowledgeCheckVerdict
) -> KnowledgeFlagFinding:
    assert verdict.reason is not None and verdict.evidence is not None
    return KnowledgeFlagFinding(
        ref=ref,
        reason=verdict.reason,
        title=verdict.title or DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
        kind="contradiction",
        evidence=verdict.evidence,
    )


def _refresh_conflict(
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
) -> tuple[str, str, str] | None:
    """Two still-correct checks that refreshed one basis item to different fingerprints:
    they disagree about the source, so neither can confirm it. Their ids and the item's
    kind, or ``None``."""

    seen: dict[tuple[str, str], tuple[str, str | None]] = {}
    for check, verdict in ran:
        if verdict.outcome != "still_correct":
            continue
        for refresh in verdict.refreshed:
            key = (refresh.kind, refresh.reference)
            earlier = seen.setdefault(key, (check.id, refresh.fingerprint))
            if earlier[1] != refresh.fingerprint:
                return earlier[0], check.id, refresh.kind
    return None


def _disagree(
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]], ref: KnowledgeRevisionRef
) -> bool:
    conflict = _refresh_conflict(ran)
    if conflict is None:
        return False
    _LOG.warning(
        "Knowledge checks %r and %r refreshed the same %s item of %s@%d differently; "
        "counting it as not checked.",
        conflict[0],
        conflict[1],
        conflict[2],
        ref.entry_id,
        ref.revision,
    )
    return True


def _refreshed_basis(
    validity: KnowledgeValidity,
    verdicts: Sequence[KnowledgeCheckVerdict],
    at: datetime,
) -> list[KnowledgeBasisItem] | None:
    """The refreshed items, dated ``at``, limited to what the revision rests on."""

    known = {(item.kind, item.reference) for item in validity.basis}
    items: dict[tuple[str, str], KnowledgeBasisItem] = {}
    for verdict in verdicts:
        for refresh in verdict.refreshed:
            key = (refresh.kind, refresh.reference)
            if key not in known:
                # A confirmation refreshes what the revision rests on; it never adds to it.
                _LOG.warning(
                    "A knowledge check refreshed %s %r, which %s@%d doesn't rest on; ignored.",
                    refresh.kind,
                    refresh.reference,
                    validity.entry_id,
                    validity.entry_revision,
                )
                continue
            items[key] = KnowledgeBasisItem(
                kind=refresh.kind,
                reference=refresh.reference,
                fingerprint=refresh.fingerprint,
                observed_at=at,
            )
    return list(items.values()) or None


async def _confirm(
    knowledge: Any,
    validity: KnowledgeValidity,
    verdicts: Sequence[KnowledgeCheckVerdict],
    at: datetime,
    *,
    every_use_only: bool = False,
    confirmed_by: KnowledgeConfirmer | None = None,
) -> KnowledgeConfirmation | None:
    """Record that the checks found ``validity``'s revision still correct.

    For a revision only ``EVERY_USE`` checks apply to (which nothing ever counts as fresh,
    so a confirmation can't make a check be skipped), a write that would change nothing
    that matters is left out: one confirmed less than ``CONFIRMATION_REWRITE_SECONDS``
    ago, with the same fingerprints. A changed fingerprint is always written.
    """

    confirm = getattr(knowledge, "confirm_entry", None)
    if not callable(confirm):
        return None
    basis = _refreshed_basis(validity, verdicts, at)
    if every_use_only and _unchanged(validity, basis, at):
        return None
    try:
        return await confirm(
            validity.entry_id,
            expected_revision=validity.entry_revision,
            confirmed_at=at,
            basis=basis,
            confirmed_by=confirmed_by,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        # Changed meanwhile, not ours to confirm, or a store without confirmations.
        _LOG.info(
            "Knowledge checks found %s@%d still correct but couldn't record it: %s",
            validity.entry_id,
            validity.entry_revision,
            type(error).__name__,
        )
        return None


def _checks_confirmer(
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
) -> KnowledgeConfirmer:
    """The registered checks as the confirmer, naming those that found it still correct:
    ``model`` when an agent's recheck was one of them, ``system`` otherwise."""

    # Imported here: the agent checks build on this module.
    from cayu.knowledge.agent_checks import AgentRecheck

    passed = [check for check, verdict in ran if verdict.outcome == "still_correct"]
    by_agent = any(isinstance(check.run, AgentRecheck) for check in passed)
    return KnowledgeConfirmer(
        type=KnowledgeActorType.MODEL if by_agent else KnowledgeActorType.SYSTEM,
        identity=KNOWLEDGE_CHECKS_CONFIRMER,
        checks=[check.id for check in passed],
    )


def _unchanged(
    validity: KnowledgeValidity, basis: list[KnowledgeBasisItem] | None, at: datetime
) -> bool:
    last = validity.last_confirmed_at
    if last is None or at - min(last, at) >= timedelta(seconds=CONFIRMATION_REWRITE_SECONDS):
        return False
    stored = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
    return all(stored.get((item.kind, item.reference)) == item.fingerprint for item in basis or ())


def _unrecorded_flag(finding: KnowledgeFlagFinding, at: datetime) -> KnowledgeFlag:
    """The flag a wrong verdict shows when there is no notice store to keep it in."""

    notice = Notice(
        key=knowledge_flag_key(finding.ref, finding.reason),
        occurrence=1,
        status="open",
        severity=finding.severity,
        title=finding.title,
        text=finding.flag_text,
        raised_at=at,
        updated_at=at,
    )
    return KnowledgeFlag(ref=finding.ref, reason=finding.reason, notice=notice)


async def _raise(
    binding: KnowledgeCheckBinding, finding: KnowledgeFlagFinding, at: datetime
) -> KnowledgeFlag:
    writer = binding.writer if binding.writer is not None else binding.notices
    if writer is None:
        return _unrecorded_flag(finding, at)
    try:
        return await raise_knowledge_flag(
            writer,
            finding.ref,
            finding.reason,
            finding.title,
            text=finding.flag_text,
            severity=finding.severity,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.warning(
            "A knowledge check found %s@%d out of date but the flag couldn't be raised: %s",
            finding.ref.entry_id,
            finding.ref.revision,
            type(error).__name__,
        )
        return _unrecorded_flag(finding, at)


async def _propose(
    checks: KnowledgeChecks,
    knowledge: Any,
    entry: KnowledgeEntry,
    check: KnowledgeCheck,
    verdict: KnowledgeCheckVerdict,
    at: datetime,
    *,
    flag: Callable[[], Awaitable[Any]] | None = None,
) -> bool:
    """What becomes of a wrong verdict's correction, when it carries one: published at
    once as the entry's next revision, proposed for review, or nothing (``"withhold"``,
    or a correction the application's rule rejects). See ``KnowledgeChecks``. ``flag``
    raises the verdict's flag before a correction is published, for a caller that hasn't
    raised it yet. True when the correction was published."""

    correction = verdict.correction
    if correction is None or checks.wrong == "withhold":
        return False
    assert verdict.reason is not None and verdict.evidence is not None
    found = {
        "reason": verdict.reason,
        "check_id": check.id,
        "evidence": verdict.evidence,
        "at": at,
    }
    route, activation = await _correction_route(checks, knowledge, entry, check, verdict, at)
    if route == "correct":
        if flag is not None:
            await flag()
        return await apply_knowledge_correction(
            knowledge,
            entry,
            correction,
            activation=activation,
            title=verdict.title or DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE,
            **found,
        )
    if route == "propose":
        await propose_knowledge_correction(knowledge, entry, correction, **found)
    return False


async def _settle_corrections(
    checks: KnowledgeChecks,
    knowledge: Any,
    entry: KnowledgeEntry,
    wrong: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    at: datetime,
    *,
    flag: Callable[[], Awaitable[Any]] | None = None,
) -> bool:
    """The corrections the wrong verdicts on one revision carry, in the checks' order,
    until one is published: the others are about the revision it replaced, and the new
    revision is judged by its checks on its own when it is next used or checked. True
    when one was published."""

    for check, verdict in wrong:
        if await _propose(checks, knowledge, entry, check, verdict, at, flag=flag):
            return True
    return False


def _start_settling(work: Awaitable[bool]) -> asyncio.Task[bool]:
    """Run ``work`` as a task kept to its end: a reader that stops waiting for it (the
    at-use deadline) doesn't cancel it, so a correction is published or proposed even
    when the application's rule takes longer than a read waits."""

    async def run() -> bool:
        return await work

    task = asyncio.ensure_future(run())
    _SETTLING.add(task)
    task.add_done_callback(_settled)
    return task


def _settled(task: asyncio.Task[bool]) -> None:
    _SETTLING.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        _LOG.warning("Settling a knowledge check's correction failed: %s", type(error).__name__)


#: Corrections being settled after a read stopped waiting for them.
_SETTLING: set[asyncio.Task[bool]] = set()


async def _correction_route(
    checks: KnowledgeChecks,
    knowledge: Any,
    entry: KnowledgeEntry,
    check: KnowledgeCheck,
    verdict: KnowledgeCheckVerdict,
    at: datetime,
) -> tuple[Literal["correct", "propose", "none"], dict[str, Any] | None]:
    """Whether to publish the verdict's correction, propose it, or write nothing, and
    what the application's rule decided when it was asked."""

    correction = verdict.correction
    assert correction is not None and verdict.reason is not None
    assert verdict.evidence is not None
    if correction.text == entry.text and correction.title in (None, entry.title):
        # It says what the revision already says: there is nothing to write.
        return "none", None
    reviewed = check.review_corrections or (
        checks.wrong == "propose"
        and (
            checks.governance is None or checks.governance.mode is KnowledgeGovernanceMode.REVIEWED
        )
    )
    if reviewed or repeats_own_correction(entry, check.id, correction):
        return "propose", None
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    proposed = await knowledge_correction_proposed(knowledge, ref, verdict.reason)
    if proposed is not False:
        # A person has it or decided it, or that can't be told: writing nothing more leaves
        # it with them, and a proposal that exists isn't written twice.
        return "propose", None
    if checks.wrong == "correct":
        return "correct", None
    assert checks.governance is not None
    decided = await decide_knowledge_correction(
        knowledge,
        entry,
        correction,
        reason=verdict.reason,
        check_id=check.id,
        evidence=verdict.evidence,
        at=at,
        governance=checks.governance,
        activation_policy=checks.activation_policy,
    )
    if decided is None:
        return "propose", None
    disposition, activation = decided
    if disposition is KnowledgeActivationDisposition.ACTIVATE:
        return "correct", activation
    if disposition is KnowledgeActivationDisposition.REJECT:
        _LOG.info("The rule for new knowledge rejected %r's correction of %s.", check.id, ref)
        return "none", None
    return "propose", None


async def _record(notices: NoticeStore, finding: KnowledgeFlagFinding) -> None:
    """Raise ``finding``'s flag; one that can't be raised is logged, and nothing more."""

    try:
        await raise_knowledge_flag(
            notices,
            finding.ref,
            finding.reason,
            finding.title,
            text=finding.flag_text,
            severity=finding.severity,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.warning(
            "A knowledge check corrected %s@%d but its flag couldn't be raised: %s",
            finding.ref.entry_id,
            finding.ref.revision,
            type(error).__name__,
        )


# Checks cut off by a deadline, kept referenced until their cancellation lands.
_ABANDONED: set[asyncio.Future[Any]] = set()


@dataclass
class KnowledgeAtUseVerdicts:
    """What the checks run at use found about the revisions about to be shown.

    ``flags`` are the open flags the checks raised (or found from this session's
    verdicts); ``unchecked`` the revisions no check could judge just now. ``existing`` is
    the open and acknowledged flags read before checking, by revision, or ``None`` when
    that read failed. ``current`` is the entry's current revision as the checks read it,
    by the revision asked about, for those still current at the end (a revision with a
    correction to settle in this run is left out, so whoever needs it reads it again).
    """

    flags: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] = field(default_factory=dict)
    unchecked: set[KnowledgeRevisionRef] = field(default_factory=set)
    existing: Mapping[KnowledgeRevisionRef, list[KnowledgeFlag]] | None = None
    current: dict[KnowledgeRevisionRef, KnowledgeEntry] = field(default_factory=dict)
    #: Revisions shown while a check of them runs on in the background.
    rechecking: set[KnowledgeRevisionRef] = field(default_factory=set)


async def _older_revision_unchecked(
    checks: KnowledgeChecks, knowledge: Any, ref: KnowledgeRevisionRef
) -> bool:
    """Whether an older revision the caller is shown counts as not checked: checks would
    judge it, but only a current revision is ever checked, so nothing can clear it."""

    try:
        older = await knowledge.get_entry(ref.entry_id, revision=ref.revision)
    except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
        return False
    if (
        not isinstance(older, KnowledgeEntry)
        or older.id != ref.entry_id
        or older.revision != ref.revision
        or checks.is_exempt(older, "at_use")
        or not any(check._may_apply(older) for check in checks.checks)
    ):
        return False
    # Whether a check would judge that revision, applies predicate included, without
    # running it; one that can't say counts as one that would.
    subject = KnowledgeCheckSubject(
        entry=older,
        validity=await _validity(knowledge, older),
        trigger="at_use",
        checked_at=checks.now(),
    )
    return any(check.applies_to(subject, any_status=True) is not False for check in checks.checks)


async def _validity(knowledge: Any, entry: KnowledgeEntry) -> KnowledgeValidity:
    try:
        confirmation = await knowledge.read_confirmation(entry.id, revision=entry.revision)
    except asyncio.CancelledError:
        raise
    except Exception:
        confirmation = None
    if not isinstance(confirmation, KnowledgeConfirmation) or (
        confirmation.entry_id != entry.id or confirmation.entry_revision != entry.revision
    ):
        confirmation = None
    return current_knowledge_validity(entry, confirmation)


async def _check_one_at_use(
    binding: KnowledgeCheckBinding,
    ref: KnowledgeRevisionRef,
    *,
    knowledge: Any,
    session_id: str | None,
    existing: Mapping[KnowledgeRevisionRef, list[KnowledgeFlag]] | None,
    now: datetime,
    deadline: float,
    turns: asyncio.Semaphore | None = None,
    current: dict[KnowledgeRevisionRef, KnowledgeEntry] | None = None,
    recorder: Any = None,
    rechecking: set[KnowledgeRevisionRef] | None = None,
) -> tuple[list[KnowledgeFlag], bool]:
    """The open flags to show for ``ref`` and whether it counts as not checked.

    ``current`` gathers the entry's current revision as read here, so what is shown for
    ``ref`` can follow its record (a check's published correction of it) without reading
    it again; a revision with a correction to settle is left out of it, so it is read again.

    The checks that proceed (``while_rechecking="proceed"``) are left running in the
    background, which records their verdicts through ``recorder`` (the caller's store,
    ``knowledge`` when ``None``); ``ref`` is then added to ``rechecking``.

    ``existing`` is the open and acknowledged flags already raised, or ``None`` when there
    is no notice store or it couldn't be read.

    One decision covers the revision. The checks that apply to it are worked out first; it
    is fresh while a confirmation is younger than the shortest window among those with a
    window. A fresh revision runs only its ``EVERY_USE`` checks. Otherwise every applicable
    check runs, except one whose own flag is on the revision or whose verdict this session
    is younger than that window. A confirmation is recorded only when the revision wasn't
    fresh and every applicable check with a window ran now and found it still correct, or
    has a person's "still correct" (an acknowledged flag) for its reason, and no check said
    wrong or couldn't tell.
    """

    checks = binding.checks
    # Read under the caller's scope: a revision it can't read is neither checked nor told.
    try:
        entry = await knowledge.get_entry(ref.entry_id)
    except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
        return [], False
    if not isinstance(entry, KnowledgeEntry) or entry.id != ref.entry_id:
        return [], False
    if current is not None:
        current[ref] = entry
    if entry.revision != ref.revision:
        applied = knowledge_correction_applied(entry)
        if (
            entry.status is KnowledgeStatus.ACTIVE
            and applied is not None
            and applied.corrected == ref
        ):
            # A check's correction replaced it; its text is shown in its place.
            return [], False
        # Only the current revision is checked: flags or confirmations on an older one,
        # which a model could ask to read, would only add noise for whoever answers them.
        return [], await _older_revision_unchecked(checks, knowledge, ref)
    if (
        entry.status is not KnowledgeStatus.ACTIVE
        or checks.is_exempt(entry, "at_use")
        or not any(check._may_apply(entry) for check in checks.checks)
    ):
        return [], False
    validity = await _validity(knowledge, entry)
    subject = KnowledgeCheckSubject(
        entry=entry, validity=validity, trigger="at_use", checked_at=now
    )
    applicable, failed = _partition(checks, subject)
    if not applicable:
        return [], bool(failed)
    windowed = checks._windowed(applicable)
    window = checks._window([*applicable, *failed])
    fresh = (
        not failed and bool(windowed) and checks._within(validity.last_confirmed_at, window, now)
    )
    flagged = {flag.reason: flag for flag in (existing or {}).get(ref, ())}
    shown: list[KnowledgeFlag] = []
    to_run: list[KnowledgeCheck] = []
    accepted = 0
    blocked = False
    for check in applicable:
        has_window = check in windowed
        kept = (
            checks._kept_wrong(_run_key(check, ref, knowledge)) if binding.notices is None else None
        )
        if kept is not None and kept.flag is not None:
            # A recheck left running found it wrong, with no notice store to keep its
            # flag: the registry kept it, and it shows on every use until a check finds
            # the revision still correct or the revision moves on.
            blocked = True
            shown.append(kept.flag)
            if has_window and checks._within(kept.at, window, now):
                continue
        if fresh and has_window:
            continue
        own = _own_flags(check, flagged)
        if own:
            # An open flag is shown by the flag lookup; an acknowledged one is a person's
            # "still correct" for that reason, which counts like the check saying so.
            # Either way the check isn't rerun.
            if any(flag.status == "open" for flag in own):
                blocked = True
            else:
                accepted += 1
            continue
        remembered = checks._remembered(session_id, check, ref, window, now, reader=knowledge)
        if remembered is not None and remembered.flag is not None and existing is not None:
            # This session found it wrong, and the flag it raised has since been resolved:
            # whoever resolved it found the cause gone, so check again.
            remembered = None
        if remembered is not None:
            if remembered.flag is not None:
                blocked = True
                if remembered.flag.status == "open" and kept is None:
                    shown.append(remembered.flag)
            continue
        to_run.append(check)
    # A revision some check couldn't judge counts as not checked even when another found
    # it wrong: with flags hidden, nothing else would keep it from looking checked.
    unsure = bool(failed)
    if not to_run:
        return shown, unsure
    proceeding = [check for check in to_run if checks._proceeds(check)]
    waiting = [check for check in to_run if check not in proceeding]
    verdicts = await _run_checks(
        checks, waiting, subject, reader=knowledge, deadline=deadline, turns=turns
    )
    wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    for check, verdict in zip(waiting, verdicts, strict=True):
        if verdict.outcome == "wrong":
            flag = await _raise(binding, _finding(check, ref, verdict), now)
            checks._remember(session_id, check, ref, _Remembered(now, flag), reader=knowledge)
            blocked = True
            if flag.status == "open":
                shown.append(flag)
                # A person's "still correct" on this reason (an acknowledged flag) stands:
                # nothing is proposed against it.
                wrong.append((check, verdict))
        elif verdict.outcome == "still_correct":
            checks._remember(session_id, check, ref, _Remembered(now), reader=knowledge)
        else:
            unsure = True
    ran = list(zip(waiting, verdicts, strict=True))
    if _disagree(ran, ref):
        unsure = True
    if any(verdict.correction is not None for _, verdict in wrong):
        # The verdicts and flags are recorded; what becomes of a correction (asking the
        # application's rule, publishing or proposing) runs to its end on its own, so a
        # rule slower than the read waits loses nothing. The read waits for it until its
        # deadline and shows what is there by then.
        settling = _start_settling(_settle_corrections(checks, knowledge, entry, wrong, now))
        loop = asyncio.get_running_loop()
        await asyncio.wait({settling}, timeout=max(0.0, deadline - loop.time()))
        if current is not None:
            # Whatever became of it, another run may have published meanwhile: what is
            # shown for the revision follows the entry as it is read again.
            current.pop(ref, None)
    # Confirmed when every applicable check ran now and found it still correct (or has a
    # person's "still correct" for its reason), EVERY_USE checks included: they are never
    # skipped, but what they find is recorded. A verdict remembered from earlier in the
    # session never counts, and a fresh revision isn't confirmed again, so its window
    # isn't reset.
    settled = not fresh and not blocked and not unsure and len(to_run) + accepted == len(applicable)
    every_use_only = not windowed and not failed
    if proceeding:
        # The checks left running confirm it, if they too find it still correct.
        started = _recheck_in_background(
            binding,
            proceeding,
            subject,
            knowledge=knowledge if recorder is None else recorder,
            session_id=session_id,
            ran=ran,
            confirm=settled,
            every_use_only=every_use_only,
        )
        if started and rechecking is not None:
            rechecking.add(ref)
        return shown, unsure or not started
    if settled:
        await _confirm(
            knowledge,
            validity,
            verdicts,
            now,
            every_use_only=every_use_only,
            confirmed_by=_checks_confirmer(ran),
        )
    return shown, unsure


def _recheck_in_background(
    binding: KnowledgeCheckBinding,
    proceeding: Sequence[KnowledgeCheck],
    subject: KnowledgeCheckSubject,
    *,
    knowledge: Any,
    session_id: str | None,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    confirm: bool,
    every_use_only: bool,
) -> bool:
    """Leave ``proceeding`` running on ``subject`` after the use; whether every one of
    them is now being rechecked, by a run started here or one already in flight.

    Nothing waits: each check takes a free slot now or isn't started (no slot is waited
    for, so a burst of uses queues nothing), and runs within its own timeout. A check
    already running on the revision (waited for, proceeding or scheduled) isn't started
    again. ``ran`` are the waited verdicts of the same use; with ``confirm`` the run
    records the confirmation once its own checks also found the revision still correct,
    and only when it started every check the use left to it.
    """

    checks = binding.checks
    ref = subject.ref
    loop = asyncio.get_running_loop()
    if binding.rechecks.sealed:
        return False
    started: list[tuple[KnowledgeCheck, asyncio.Task[Any], float]] = []
    landings: list[Callable[[], None]] = []
    all_started = True
    none_in_flight = True
    for check in proceeding:
        landed = checks._claim(_run_key(check, ref, knowledge))
        if landed is None:
            # Being rechecked already; that run records its own verdict.
            none_in_flight = False
            continue
        # A check allowed to wait longer at use holds a scheduled slot too, here as when
        # the use waits for it, so such checks never take more than the scheduled share.
        share = check.at_use_wait_seconds is not None
        got = not share or checks._scheduled_slots.try_acquire()
        if got and not checks._slots.try_acquire():
            got = False
            if share:
                checks._scheduled_slots.release()
        if not got:
            landed()
            all_started = False
            _LOG.warning(
                "Knowledge check %r found no free slot to recheck %s@%d in the background.",
                check.id,
                ref.entry_id,
                ref.revision,
            )
            continue
        landings.append(landed)
        task = _launch(checks, check, subject, share)
        started.append((check, task, loop.time() + checks._timeout(check)))
    if not started:
        return all_started
    run = loop.create_task(
        _record_recheck(
            binding,
            started,
            subject,
            knowledge=knowledge,
            session_id=session_id,
            ran=ran,
            confirm=confirm and all_started and none_in_flight,
            every_use_only=every_use_only,
        )
    )
    run.add_done_callback(functools.partial(_recheck_ended, started, landings))
    tasks = [task for _, task, _ in started]
    if not (binding.rechecks.add(run, tasks) and checks._rechecks.add(run, tasks)):
        # Closed between the look above and now: it records nothing.
        run.cancel()
        return False
    return all_started


def _recheck_ended(
    started: Sequence[tuple[KnowledgeCheck, asyncio.Task[Any], float]],
    landings: Sequence[Callable[[], None]],
    run: asyncio.Task[Any],
) -> None:
    """A background recheck ended, however: its checks are no longer in flight, and any
    it never got to wait for (cancelled before it started) are cancelled, unless a
    cancellation is already pending in them."""

    for landed in landings:
        landed()
    for _, task, _ in started:
        cancel_once(task)
    if not run.cancelled() and run.exception() is not None:
        _LOG.warning(
            "A knowledge recheck left running after its use failed: %s",
            type(run.exception()).__name__,
        )


async def _record_recheck(
    binding: KnowledgeCheckBinding,
    started: Sequence[tuple[KnowledgeCheck, asyncio.Task[Any], float]],
    subject: KnowledgeCheckSubject,
    *,
    knowledge: Any,
    session_id: str | None,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    confirm: bool,
    every_use_only: bool,
) -> None:
    """Wait for the checks a use left running and record their verdicts as a waited use
    would, at the use's time and in its reader's scope (``knowledge``). It holds the
    session's id, never the session: the session may have ended by now.

    A revision that stopped being current or active meanwhile gets nothing: the verdict
    is about a revision no longer shown. Cancelled (the application shuts down), it
    records nothing more and ends once its checks have.
    """

    checks = binding.checks
    ref = subject.ref
    now = subject.checked_at
    try:
        verdicts = list(
            await asyncio.gather(
                *(_verdict(check, subject, task, ends) for check, task, ends in started)
            )
        )
        try:
            current = await knowledge.get_entry(ref.entry_id)
        except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
            current = None
        if (
            not isinstance(current, KnowledgeEntry)
            or current.revision != ref.revision
            or current.status is not KnowledgeStatus.ACTIVE
        ):
            _LOG.info(
                "%s@%d changed while it was rechecked; its verdicts are not recorded.",
                ref.entry_id,
                ref.revision,
            )
            for check, _, _ in started:
                checks._keep_wrong(_run_key(check, ref, knowledge), None)
            return
        background = [
            (check, verdict) for (check, _, _), verdict in zip(started, verdicts, strict=True)
        ]
        settled = confirm
        wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
        for check, verdict in background:
            if verdict.outcome == "wrong":
                flag = await _raise(binding, _finding(check, ref, verdict), now)
                checks._remember(session_id, check, ref, _Remembered(now, flag), reader=knowledge)
                if binding.notices is None:
                    # No later use could read the flag back: nothing kept it.
                    checks._keep_wrong(_run_key(check, ref, knowledge), _Remembered(now, flag))
                settled = False
                if flag.status == "open":
                    # A person's "still correct" on this reason (an acknowledged flag)
                    # stands: nothing is proposed against it.
                    wrong.append((check, verdict))
            elif verdict.outcome == "still_correct":
                checks._remember(session_id, check, ref, _Remembered(now), reader=knowledge)
                checks._keep_wrong(_run_key(check, ref, knowledge), None)
            else:
                settled = False
        if any(verdict.correction is not None for _, verdict in wrong):
            # Every flag is raised first, as at a waited use: a correction that is
            # published moves the entry on, and the other verdicts are about the revision
            # it replaced. Nothing waits on this run, so it settles them to the end.
            await _settle_corrections(checks, knowledge, subject.entry, wrong, now)
        every = [*ran, *background]
        if settled and not _disagree(every, ref):
            await _confirm(
                knowledge,
                subject.validity,
                [verdict for _, verdict in every],
                now,
                every_use_only=every_use_only,
                confirmed_by=_checks_confirmer(every),
            )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.warning(
            "A knowledge recheck of %s@%d couldn't record its verdicts: %s",
            ref.entry_id,
            ref.revision,
            type(error).__name__,
        )
    finally:
        # Its checks end before it does, so none outlives the application's drain. One
        # already cancelled (by its timeout, or by this run being cancelled) may be cleaning
        # up: it is waited for, not cancelled again.
        left = [task for _, task, _ in started if not task.done()]
        for task in left:
            cancel_once(task)
        if left:
            await asyncio.wait(left)


async def check_knowledge_at_use(
    binding: KnowledgeCheckBinding,
    refs: Sequence[KnowledgeRevisionRef],
    *,
    knowledge: Any,
    session_id: str | None,
    flag_timeout_seconds: float = 2.0,
) -> KnowledgeAtUseVerdicts:
    """Run the bound checks on exactly ``refs``, within the binding's deadline. With
    checks off at use (``at_use=False``) only the flags already raised are read.
    A check with its own ``at_use_wait_seconds`` is waited for that long instead.

    The flags already raised on them are read first, within ``flag_timeout_seconds`` (the
    same budget the flag lookup has without checks); the checks' own deadline starts after
    it. Never raises but for cancellation: a revision whose checks didn't finish by the
    deadline, or failed, counts as not checked.
    """

    checks = binding.checks
    wanted = list(dict.fromkeys(refs))
    result = KnowledgeAtUseVerdicts(existing={})
    if not wanted:
        return result
    loop = asyncio.get_running_loop()
    now = checks.now()
    checked, beyond = wanted[:MAX_KNOWLEDGE_CHECKS_PER_USE], wanted[MAX_KNOWLEDGE_CHECKS_PER_USE:]
    result.unchecked.update(beyond)
    existing: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] | None = None
    result.existing = None
    if binding.notices is not None:
        try:
            async with asyncio.timeout(flag_timeout_seconds):
                existing = await current_knowledge_flags(
                    binding.notices, wanted, statuses=("open", "acknowledged")
                )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # Raising is idempotent and keeps a person's answer, so checking without
            # knowing the flags already raised is safe; only the marks need saying.
            _LOG.warning(
                "Knowledge flags could not be read before checking: %s", type(error).__name__
            )
        else:
            result.existing = existing
    if not binding.active:
        # No check runs at use (``at_use=False``); what the checks recorded, the flags
        # just read, is still shown.
        result.unchecked.clear()
        return result
    deadline = loop.time() + checks.deadline_seconds
    # Store calls go a few at a time; the checks are bounded across the whole process by
    # the registry's slots. A revision no check applies to, or a fresh one, never waits
    # behind another revision's checks.
    limited = _LimitedReader(knowledge, asyncio.Semaphore(checks.max_concurrency))
    # At most this many of the result's checks wait for or hold a slot at once.
    turns = asyncio.Semaphore(checks.max_concurrency)

    async def one(ref: KnowledgeRevisionRef) -> tuple[list[KnowledgeFlag], bool]:
        try:
            return await _check_one_at_use(
                binding,
                ref,
                knowledge=limited,
                session_id=session_id,
                existing=existing,
                now=now,
                deadline=deadline,
                turns=turns,
                current=result.current,
                recorder=knowledge,
                rechecking=result.rechecking,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            _LOG.warning(
                "Knowledge checks failed on %s@%d: %s",
                ref.entry_id,
                ref.revision,
                type(error).__name__,
            )
            return [], True

    # The result waits for its slowest check: the registry's deadline, or longer for a
    # check given its own wait at use.
    until = deadline + max(
        [
            0.0,
            *(
                check.at_use_wait_seconds - checks.deadline_seconds
                for check in checks.checks
                if check.at_use_wait_seconds is not None
            ),
        ]
    )
    tasks = {asyncio.ensure_future(one(ref)): ref for ref in checked}
    try:
        done, pending = await asyncio.wait(tasks, timeout=max(0.0, until - loop.time()))
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        raise
    for task in pending:
        # Not awaited: a store slow to notice the cancellation mustn't hold up the result.
        task.cancel()
        _ABANDONED.add(task)
        task.add_done_callback(_ABANDONED.discard)
        result.unchecked.add(tasks[task])
    if pending:
        _LOG.warning("Knowledge checks on %d revisions passed their deadline.", len(pending))
    for task in done:
        ref = tasks[task]
        flags, unsure = task.result()
        if flags:
            result.flags[ref] = flags
        if unsure:
            result.unchecked.add(ref)
    # Not checked wins: some check on it could not be started or didn't finish.
    result.rechecking -= result.unchecked
    return result


# ---------------------------------------------------------------------------
# The scheduled trigger
# ---------------------------------------------------------------------------


def knowledge_check_producer(
    checks: KnowledgeChecks,
    store: Any,
    notices: NoticeStore,
    *,
    namespace: str,
    access_scope: KnowledgeAccessScope,
    labels: dict[str, str] | None = None,
    max_entries: int = 1000,
    pass_deadline_seconds: float = DEFAULT_KNOWLEDGE_CHECK_PASS_DEADLINE_SECONDS,
    id: str = "cayu.knowledge-checks",
    version: str = "1",
) -> KnowledgeFlagProducer:
    """A producer for ``KnowledgeFlagMaintenance`` that runs the registered checks.

    Each pass reads up to ``max_entries`` active entries in ``namespace`` and ``labels``,
    runs the checks that apply to each and are due (no confirmation within their
    freshness, or a flag of their own to recheck), records a confirmation when every check
    run on a revision finds it still correct, and finds each wrong verdict as a
    ``contradiction`` with its evidence. A check that can't tell, or wasn't due, keeps the
    flags it raised on that revision; the pass resolves the others it no longer finds.
    Past ``max_entries`` the scan is incomplete and resolves no flag on a current, active
    revision; flags on entries that are gone or on revisions no longer current or active
    still settle. Register the checks
    before building it: the producer owns the reasons they own then.

    Its checks take at most half the registry's slots (the scheduled share; with one slot,
    that slot, shared with checks at use), so with two or more slots checks at use always
    find room; it works on as many entries at once as that share. A check
    waits for a slot at most ``SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS``, never past
    the pass's deadline, then runs within its own timeout; a check that ignores
    cancellation isn't waited for. No entry is started after ``pass_deadline_seconds``
    (15 minutes by default): the scan is then incomplete, so no flag on a current, active
    revision is resolved on its strength, and each pass starts at a random point so the next one reaches what this
    one missed. Slot waits are cut at the deadline, so a pass takes at most the deadline
    plus one check timeout, beyond store calls in flight, which aren't timed here, as in
    any flag pass.
    """

    if not isinstance(checks, KnowledgeChecks):
        raise TypeError("checks must be KnowledgeChecks.")
    if not isinstance(notices, NoticeStore):
        raise TypeError("notices must be a NoticeStore.")
    if type(max_entries) is not int or not 1 <= max_entries <= 100_000:
        raise ValueError("max_entries must be an int between 1 and 100000.")
    reasons = checks.reasons
    if not reasons:
        raise ValueError("Register at least one check before building its producer.")
    pass_deadline = _seconds(pass_deadline_seconds, "pass_deadline_seconds", maximum=86_400)
    scope_labels = dict(labels or {})
    reader = scoped_knowledge_reader(store, access_scope)

    async def scan() -> KnowledgeFlagScan:
        now = checks.now()
        loop = asyncio.get_running_loop()
        ends = loop.time() + pass_deadline
        # Exempt entries are passed over as they are listed, so they never take the place
        # of one a check would judge; they aren't covered, so their flags stay as they are.
        entries, complete = await _active_entries(
            store,
            namespace=namespace,
            labels=scope_labels,
            access_scope=access_scope,
            max_entries=max_entries,
            skip=functools.partial(checks.is_exempt, trigger="scheduled"),
            ends=ends,
        )
        existing: dict[KnowledgeRevisionRef, dict[str, KnowledgeFlag]] = {}
        found_flags = await current_knowledge_flags(
            notices,
            [KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision) for entry in entries],
            statuses=("open", "acknowledged"),
        )
        for listed in found_flags.values():
            for flag in listed:
                if flag.reason in reasons:
                    existing.setdefault(flag.ref, {})[flag.reason] = flag
        # As many entries at once as the scheduled share of the slots runs checks for.
        limit = asyncio.Semaphore(checks._scheduled_slots.limit)
        turns = asyncio.Semaphore(checks.max_concurrency)
        # No state is kept between passes, so each starts at a random point: entries a
        # pass ran out of time for come early in a later one.
        if entries:
            start = random.randrange(len(entries))
            entries = entries[start:] + entries[:start]

        async def one(entry: KnowledgeEntry) -> list[KnowledgeFlagFinding] | None:
            async with limit:
                if loop.time() >= ends:
                    return None
                return await _scan_entry(
                    checks, entry, reader, existing, now, ends, turns, notices=notices
                )

        found = await asyncio.gather(*(one(entry) for entry in entries))
        scanned = [
            entry for entry, listed in zip(entries, found, strict=True) if listed is not None
        ]
        if len(scanned) < len(entries):
            _LOG.warning(
                "The knowledge check pass reached its deadline after %d of %d entries.",
                len(scanned),
                len(entries),
            )
        return KnowledgeFlagScan(
            findings=tuple(finding for listed in found if listed for finding in listed),
            complete=complete and len(scanned) == len(entries),
            covered=frozenset(entry.id for entry in scanned),
        )

    return KnowledgeFlagProducer(id=id, version=version, reasons=reasons, scan=scan)


def _kept(flags: Iterable[KnowledgeFlag]) -> list[KnowledgeFlagFinding]:
    """Findings that keep flags as they are, for a check that couldn't say this time."""

    return [
        KnowledgeFlagFinding(
            ref=flag.ref,
            reason=flag.reason,
            title=flag.title,
            text=flag.text,
            severity=flag.notice.severity,
        )
        for flag in flags
    ]


def _own_flags(check: KnowledgeCheck, flagged: Mapping[str, KnowledgeFlag]) -> list[KnowledgeFlag]:
    return [flagged[reason] for reason in sorted(check.reasons) if reason in flagged]


async def _scan_entry(
    checks: KnowledgeChecks,
    entry: KnowledgeEntry,
    reader: Any,
    existing: Mapping[KnowledgeRevisionRef, Mapping[str, KnowledgeFlag]],
    now: datetime,
    wait_until: float | None = None,
    turns: asyncio.Semaphore | None = None,
    *,
    notices: NoticeStore | None = None,
) -> list[KnowledgeFlagFinding]:
    """The findings for one current revision, by the same decision as at use, except that a
    check with a flag of its own on the revision always reruns to see if the cause is gone.
    A correction published now raises its flag in ``notices`` first: the pass raises flags
    only on current revisions, and the flag is the record of what the check found."""

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    flagged = existing.get(ref, {})
    if checks.is_exempt(entry, "scheduled"):
        return _kept(flagged.values())
    validity = await _validity(reader, entry)
    subject = KnowledgeCheckSubject(
        entry=entry, validity=validity, trigger="scheduled", checked_at=now
    )
    applicable, failed = _partition(checks, subject)
    # A check that couldn't say whether it applies keeps its flags, as if it couldn't tell.
    findings = [finding for check in failed for finding in _kept(_own_flags(check, flagged))]
    if not applicable:
        return findings
    windowed = checks._windowed(applicable)
    window = checks._window([*applicable, *failed])
    fresh = (
        not failed and bool(windowed) and checks._within(validity.last_confirmed_at, window, now)
    )
    # A fresh revision runs its EVERY_USE checks and the checks with a flag of their own on
    # it, to see whether the cause is gone; otherwise every applicable check runs.
    to_run = [
        check
        for check in applicable
        if not fresh or check not in windowed or _own_flags(check, flagged)
    ]
    if not to_run:
        return findings
    verdicts = await _run_checks(
        checks, to_run, subject, reader=reader, wait_until=wait_until, turns=turns
    )
    # Confirmed when every applicable check ran now (EVERY_USE ones included) and found it
    # still correct, or wrong only on a reason a person said is still correct.
    settled = not failed and len(to_run) == len(applicable)
    wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    wrong_findings: list[KnowledgeFlagFinding] = []
    for check, verdict in zip(to_run, verdicts, strict=True):
        if verdict.outcome == "wrong":
            findings.append(_finding(check, ref, verdict))
            accepted = flagged.get(verdict.reason or "")
            # A person's "still correct" on this reason counts as the check saying so.
            if accepted is None or accepted.status != "acknowledged":
                settled = False
                wrong.append((check, verdict))
                wrong_findings.append(findings[-1])
        elif verdict.outcome == "cannot_tell":
            findings += _kept(_own_flags(check, flagged))
            settled = False
    ran = list(zip(to_run, verdicts, strict=True))
    if _disagree(ran, ref):
        # As if both couldn't tell: no confirmation, and their flags stay.
        settled = False
        findings += [
            finding
            for check, verdict in ran
            if verdict.outcome == "still_correct"
            for finding in _kept(_own_flags(check, flagged))
        ]
    if wrong:

        async def record_all() -> None:
            # The pass raises flags only on current revisions: before a correction replaces
            # this one, every wrong verdict on it is recorded as its flag.
            assert notices is not None
            for finding in wrong_findings:
                await _record(notices, finding)

        await _settle_corrections(
            checks, reader, entry, wrong, now, flag=None if notices is None else record_all
        )
    if settled:
        await _confirm(
            reader,
            validity,
            verdicts,
            now,
            every_use_only=not windowed,
            confirmed_by=_checks_confirmer(ran),
        )
    return findings


# ---------------------------------------------------------------------------
# The check Cayu ships
# ---------------------------------------------------------------------------


def valid_until_check(
    *,
    reason: str = "valid_until_passed",
    id: str = "cayu.valid-until",
) -> KnowledgeCheck:
    """A check that flags an entry once its ``valid_until`` has passed.

    It needs no basis and no application code, and applies only to entries whose
    ``valid_until`` is at or before the runner's time, so it says nothing about the others.
    It runs on every use; once it has flagged a revision the flag shows until the entry
    is edited or retired, or a person confirms it.
    """

    knowledge_flag_reason(reason)

    def passed(subject: KnowledgeCheckSubject) -> bool:
        until = subject.validity.valid_until
        return until is not None and until <= subject.checked_at

    async def run(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        until = subject.validity.valid_until
        assert until is not None
        return KnowledgeCheckVerdict.wrong(
            reason,
            KnowledgeContradictionEvidence(
                source="valid_until",
                summary=f"It was expected to hold until {until.isoformat()}, which has passed.",
            ),
            title="Its valid-until date has passed",
        )

    return KnowledgeCheck(
        id=id,
        reasons=frozenset({reason}),
        run=run,
        applies=passed,
        without_basis=True,
        fresh_for=EVERY_USE,
        title="Valid-until date",
    )


__all__ = [
    "CONFIRMATION_REWRITE_SECONDS",
    "DEFAULT_KNOWLEDGE_CHECK_CONCURRENCY",
    "DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS",
    "DEFAULT_KNOWLEDGE_CHECK_FLAG_TITLE",
    "DEFAULT_KNOWLEDGE_CHECK_FRESHNESS",
    "DEFAULT_KNOWLEDGE_CHECK_PASS_DEADLINE_SECONDS",
    "DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS",
    "EVERY_USE",
    "MAX_KNOWLEDGE_CHECKS_PER_USE",
    "MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS",
    "MAX_REMEMBERED_SESSION_VERDICTS",
    "MIN_KNOWLEDGE_CHECK_SECONDS",
    "SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS",
    "KnowledgeAtUseVerdicts",
    "KnowledgeBasisRefresh",
    "KnowledgeCheck",
    "KnowledgeCheckBinding",
    "KnowledgeCheckFunction",
    "KnowledgeCheckHealth",
    "KnowledgeCheckOutcome",
    "KnowledgeCheckSubject",
    "KnowledgeCheckTrigger",
    "KnowledgeCheckVerdict",
    "KnowledgeChecks",
    "KnowledgeCorrection",
    "KnowledgeReader",
    "KnowledgeUncheckedDisplay",
    "KnowledgeWhileRechecking",
    "KnowledgeWrongHandling",
    "check_knowledge_at_use",
    "current_knowledge_checks",
    "current_knowledge_reader",
    "knowledge_check_producer",
    "knowledge_checks_scope",
    "knowledge_reader_for",
    "knowledge_reader_scope",
    "scoped_knowledge_reader",
    "valid_until_check",
]
