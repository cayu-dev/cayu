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
through the flag maintenance pass (:func:`knowledge_check_producer`).

What is kept: a wrong verdict's flag and evidence text (read with
``cayu.knowledge.flags.list_knowledge_flags``), its proposed correction, and the latest
confirmation of a revision (``KnowledgeStore.read_confirmation``), which replaces the one
before it. There is no history of check runs. Checks look at kept (active) entries only; to
check a note before it is kept, such as a quote against its source, use a
``KnowledgeActivationPolicy`` (``cayu.knowledge.governance``).

How long "still correct" lasts is each check's freshness (``fresh_for``). By default a
plain check is cheap, comparing what the revision rests on with the source, so it runs on
every use (``EVERY_USE``), but not again while the revision was confirmed within
``plain_floor`` (a minute; an hour on a scheduled pass).
An agent's recheck (``cayu.knowledge.agent_checks``) is costly, so it runs only when what
the revision rests on changed (``UNTIL_CHANGED``): the plain checks run first, and when
nothing is new and every fingerprinted item the recheck looks at was just refreshed to the
fingerprint recorded, the confirmation stands for the recheck. Only that positive evidence
counts: a revision whose items no plain check refreshed can't be seen to change, and a
recheck there stands in the session that ran it for up to a day, and while the confirmation is
younger than ``unwatched_floor`` (an hour; a day on a scheduled pass, or at use for a
recheck that doesn't run at use). A recheck never reruns within ``recheck_floor`` (ten
minutes) of the stored confirmation; a change seen within it marks the revision "Not
checked" until the recheck may run.
One that can't tell writes no confirmation, so an agent's recheck whose run the model
answered and that ended without saying still correct or wrong (can't tell, failed or
timed out) isn't started again on that revision within ``recheck_floor`` of that run's
end, in any session of this process, whatever changed meanwhile: the revision is marked
"Not checked" as when the floor holds a change. A run the model never answered (refused
for budget or provider capacity, a provider error or a timeout before any output)
doesn't count, a later still correct or wrong clears it, and a change the application
reports (``cayu.knowledge.on_change``) runs it regardless.
An explicit ``EVERY_USE`` runs on every use, with no
floor. A ``timedelta`` (the registry's or the check's) keeps a time window instead, of at
most that long: a revision is fresh, and runs none of the checks with a window, while its
latest confirmation is younger than the shortest window; a verdict in the same session
younger than that window stands too. A change runs every check that watches it, though:
one spared by its window (or the plain floor, or the session's memory) whose watched
kind (``basis_kinds``) any check that ran just saw change runs in the same record, until
nothing new wakes. One with no ``basis_kinds`` keeps its pure time window. A stored
fingerprint moves only once every check watching it judged the change, and a change one
of them hasn't judged is always visible (the entry isn't shown as checked) and always due
(that check runs on the next use, whatever its window or floor). A check with an open flag of its own on the
revision isn't rerun at use; one whose flags on the revision are all acknowledged runs by
its ordinary freshness from its latest acknowledgement time. A revision is confirmed only when every applicable check ran
then and found it still correct, or stands.

At use the model waits for the verdicts by default. With ``while_rechecking="proceed"`` it
is shown the entry at once, marked as being rechecked, and the check finishes in the
background; its verdict is recorded the same way, for later uses to see. The floors decide
whether a check runs at all, before it is started either way.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
import random
import re
import secrets
import threading
from collections import Counter, OrderedDict
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)
from cayu.knowledge._background_checks import BackgroundRechecks, cancel_once
from cayu.knowledge._cannot_tell_flags import (
    RECHECK_CANNOT_TELL_REASON,
    ask_about_cannot_tell,
    asks,
    cannot_tell_finding,
    may_ask,
)
from cayu.knowledge._check_slots import CheckSlots
from cayu.knowledge._confirmation_rules import (
    _confirmation_arguments,
    _knowledge_check_renewals,
    _knowledge_confirmation,
    _newer_items,
)
from cayu.knowledge._flag_views import VALID_UNTIL_PASSED_REASON
from cayu.knowledge._review_wait import bind_application
from cayu.knowledge._store_tokens import STORE_TOKENS
from cayu.knowledge.access import intersect_scope, runtime_knowledge_operation
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDisposition,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.base import current_knowledge_entries
from cayu.knowledge.corrections import (
    apply_knowledge_correction,
    check_correction_support,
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
    _active_entries_query,
    _current_flag_maintenance_writer,
)
from cayu.knowledge.flags import (
    KnowledgeFlag,
    NoticeWriter,
    StoreFlags,
    UnrecordedKnowledgeFlag,
    _checked_knowledge_evidence_audience,
    knowledge_flag_audience,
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
    refreshed_knowledge_basis,
)
from cayu.knowledge.scopes import (
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
    knowledge_review_scope,
)
from cayu.knowledge.search import encode_knowledge_list_cursor
from cayu.knowledge.usage import knowledge_reader_store_id
from cayu.notices import Notice, NoticeStore, _same_stored_text, bound_text_audience

if TYPE_CHECKING:
    from cayu.knowledge._change_evidence import ChangeEvidence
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
#: A freshness that reruns a check on every use. The default for a plain check.
EVERY_USE: Literal["every_use"] = "every_use"
#: A freshness under which a check's "still correct" lasts until what the revision rests
#: on changes, as the ``EVERY_USE`` checks see it. The default for an agent's recheck.
UNTIL_CHANGED: Literal["until_changed"] = "until_changed"

#: ``plain_floor``: how long a confirmation (or, in this process, plain checks that just
#: found nothing changed) spares a revision's plain checks that set no freshness, at use.
DEFAULT_PLAIN_FLOOR = timedelta(seconds=60)
#: ``recheck_floor``: least time after a confirmation before an ``UNTIL_CHANGED`` check on
#: that revision runs again, counted from the stored confirmation; and before an agent's
#: recheck runs again after a run of it in this process that couldn't tell.
DEFAULT_RECHECK_FLOOR = timedelta(minutes=10)
#: ``unwatched_floor``: for a revision whose change no plain check can show, how long a
#: confirmation spares an ``UNTIL_CHANGED`` check at use, across sessions.
DEFAULT_UNWATCHED_FLOOR = timedelta(hours=1)
#: The plain floor on a scheduled pass: use covers the entries people use.
_PLAIN_FLOOR_SCHEDULED = timedelta(hours=1)
#: The unwatched floor on a scheduled pass, and at use for a recheck that doesn't run at
#: use: sized for a model run per entry.
#: Also the ceiling on how long a remembered verdict stands at use without a rerun (a
#: session's, and a member binding's shadow of the record): sessions can run for months.
_UNWATCHED_FLOOR_SCHEDULED = timedelta(days=1)
#: At use, a plain check that couldn't run (no slot, out of time) on a revision confirmed
#: within this doesn't mark it "Not checked".
_NOT_RUN_GRACE = timedelta(hours=1)
#: With no notice store, how long a wrong verdict a recheck left running kept spares the
#: check that found it, on the default freshness or a recheck: nothing else settles it.
_KEPT_WRONG_FOR = timedelta(hours=1)
#: A plain-only confirmation with unchanged fingerprints isn't rewritten until it is this
#: old (an explicit ``EVERY_USE`` keeps ``CONFIRMATION_REWRITE_SECONDS``).
_PLAIN_REWRITE_SECONDS = 3600.0
#: A fingerprint that changes again within this of a confirmation is logged once: a
#: source whose fingerprint changes on every read reruns the recheck every
#: ``recheck_floor``.
NOISY_FINGERPRINT_SECONDS = 300.0
#: Most revisions kept per process for "plain checks just found nothing changed".
MAX_REMEMBERED_WATCHED = 4096
#: How long the model waits, in total, for the checks on one result.
DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS = 2.0
#: How long one check may take on one revision.
DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS = 1.0
#: How many revisions are checked at once.
DEFAULT_KNOWLEDGE_CHECK_CONCURRENCY = 8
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
    #: Also on can't tell, optionally: who couldn't tell and why (``ask_on_cannot_tell``).
    evidence: KnowledgeContradictionEvidence | None = None
    title: str | None = None
    #: Wrong: what the revision should say instead, when the check knows the fix.
    correction: KnowledgeCorrection | None = None
    #: Wrong, or can't tell with evidence: who the evidence and correction may be shown to
    #: (``cayu.knowledge.flags.knowledge_evidence_audience``); ``None``: anyone.
    audience: str | None = None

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

    @field_validator("audience")
    @classmethod
    def validate_audience(cls, value: object) -> str | None:
        # One that isn't an audience reads as what can't be told; the flag is still raised.
        return None if value is None else _checked_knowledge_evidence_audience(value)

    @model_validator(mode="after")
    def validate_outcome(self) -> KnowledgeCheckVerdict:
        wrong = self.outcome == "wrong"
        cited = self.evidence is not None
        if wrong != (self.reason is not None) or (wrong and not cited):
            raise ValueError("reason and evidence are required for a wrong verdict.")
        if self.outcome == "still_correct" and cited:
            raise ValueError("A still-correct verdict carries no evidence.")
        if self.title is not None and not wrong:
            raise ValueError("Only a wrong verdict has a title.")
        if self.correction is not None and not wrong:
            raise ValueError("Only a wrong verdict carries a correction.")
        if self.audience is not None and not cited:
            raise ValueError("Only a verdict with evidence carries an audience.")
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
        audience: str | None = None,
    ) -> KnowledgeCheckVerdict:
        """``evidence`` names the source and says what it shows, without private content;
        it is the flag's text, which the inbox and the model read. ``correction`` is the
        fix, when the check knows it; what happens to it is the registry's ``wrong``.
        ``audience`` limits who is shown the evidence and a proposed correction's text."""

        return cls(
            outcome="wrong",
            reason=reason,
            evidence=evidence,
            title=title,
            correction=correction,
            audience=audience,
        )

    @classmethod
    def cannot_tell(
        cls,
        evidence: KnowledgeContradictionEvidence | None = None,
        *,
        audience: str | None = None,
    ) -> KnowledgeCheckVerdict:
        """``evidence``, when given, names who couldn't tell and says why; with
        ``KnowledgeChecks(ask_on_cannot_tell=True)`` an agent's recheck that gives it asks
        a person, with a flag of reason ``RECHECK_CANNOT_TELL_REASON``."""

        return cls(outcome="cannot_tell", evidence=evidence, audience=audience)


CANNOT_TELL = KnowledgeCheckVerdict.cannot_tell()
#: Can't tell because the check never ran to the end: no slot, too late to start, or out
#: of time. Kept apart (by identity) from a check that ran and couldn't tell, so it isn't
#: taken for news about the source.
_NOT_RUN = KnowledgeCheckVerdict(outcome="cannot_tell")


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
KnowledgeCheckFreshness = timedelta | Literal["every_use", "until_changed"]


#: The member binding the work running here is under, by digest, and the labels it runs
#: as (``_caller_access``); ``None`` outside one.
_CallerAccess = tuple[str, tuple[tuple[str, str], ...]] | None

#: One run of a check: the check's id, the exact revision, the store and access scope it
#: reads and records through (``_reader_identity``) and, for an agent's recheck, the
#: caller's access its run keeps (``_caller_access``).
_RunKey = tuple[str, KnowledgeRevisionRef, tuple[int, str | None], _CallerAccess]


def _caller_access(pinned: bool) -> _CallerAccess:
    """What of the caller's access an agent's recheck started here keeps: the member
    binding (by ``binding_sha256``), which the run is admitted, bounded and owned under
    (``AgentRecheck._shared``), and, unless the check pins labels (``pinned``), the labels
    the bound work runs as. ``None`` outside a binding. Runs, and what is remembered of
    them, are kept apart by it, so callers under different bindings never share one.

    The labels count only then because ``CayuApp.run`` gives a bound run without labels of
    its own those of the work it starts in (``request.labels or
    current_execution_labels()``); a check that pins labels gives its run the entry's
    values for every pinned key, so the run has labels and the caller's don't reach it."""

    from cayu.resource_access import binding_sha256, current_binding, current_execution_labels

    binding = current_binding()
    if binding is None:
        return None
    labels = () if pinned else tuple(sorted(current_execution_labels().items()))
    return binding_sha256(binding), labels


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


#: Whose in-process memory of a revision a use reads and writes: the store and scope it
#: reads through (``_reader_identity``) and, under a member binding, the binding and the
#: labels its work runs as (``_caller_access``).
_Here = tuple[int, str | None] | tuple[int, str | None, _CallerAccess]


def _here(identity: tuple[int, str | None] | None) -> _Here | None:
    access = _caller_access(False)
    return identity if identity is None or access is None else (*identity, access)


def _run_key(check: KnowledgeCheck, ref: KnowledgeRevisionRef, reader: Any) -> _RunKey | None:
    identity = _reader_identity(reader)
    if identity is None:
        return None
    # A plain check is given the subject alone; an agent's recheck runs under the
    # caller's binding, so it is kept apart by it as its sharing key is.
    if not _is_agent_recheck(check):
        return (check.id, ref, identity, None)
    pinned = bool(getattr(check.run, "pinned_label_keys", ()))
    return (check.id, ref, identity, _caller_access(pinned))


def _token_of(key: _RunKey) -> int:
    return key[2][0]


def _nothing() -> None:
    return None


def _refuse_proceeding_withheld(
    unchecked: KnowledgeUncheckedDisplay,
    while_rechecking: KnowledgeWhileRechecking,
    ask_wait: timedelta | None = None,
) -> None:
    if unchecked == "withhold" and while_rechecking == "proceed":
        raise ValueError(
            "while_rechecking='proceed' shows an entry before any check judged it, which "
            "unchecked='withhold' refuses; choose one."
        )
    if ask_wait is not None and while_rechecking == "proceed":
        raise ValueError(
            "while_rechecking='proceed' shows an entry before any check judged it, which "
            "ask_wait refuses while a person is asked; choose one."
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
    if value == UNTIL_CHANGED:
        return UNTIL_CHANGED
    if not isinstance(value, timedelta) or value < timedelta(0):
        raise ValueError(
            f"{field_name} must be a non-negative timedelta, 'every_use' or 'until_changed'."
        )
    return value


def _window_length(value: object, field_name: str) -> timedelta:
    if not isinstance(value, timedelta) or value < timedelta(0):
        raise ValueError(f"{field_name} must be a non-negative timedelta.")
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
    ``timeout_seconds``, ``fresh_for`` and ``while_rechecking`` override the registry's
    for this check: a cheap check can keep the model waiting for its verdict while a slow
    one lets it proceed. With no ``fresh_for`` set, a plain check runs on every use
    (``EVERY_USE``) and an agent's recheck only when what the revision rests on changed
    (``UNTIL_CHANGED``). Give a plain check that is costly to run
    ``fresh_for=UNTIL_CHANGED`` to treat it as a recheck.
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
    listed without its text). ``fresh_for`` is how long a confirmation spares the checks
    that don't set their own: ``None`` (the default) picks by check, ``EVERY_USE`` for a
    plain check and ``UNTIL_CHANGED`` for an agent's recheck; a ``timedelta`` or either
    value applies to all of them, except that ``EVERY_USE`` never applies to an agent's
    recheck, which keeps ``UNTIL_CHANGED``. The floors bound how often the default
    freshness runs checks, each counted from the revision's stored confirmation:
    ``plain_floor`` spares plain checks that set no freshness, at use (an explicit
    ``EVERY_USE`` is never spared; a scheduled pass uses an hour); ``recheck_floor`` is
    the least time after a confirmation before an ``UNTIL_CHANGED`` check runs again,
    and after an agent's recheck that the model answered and that couldn't tell before
    it starts again (:meth:`_recheck_held`);
    ``unwatched_floor``
    spares one at use on a revision whose change no plain check can show (a day on a
    scheduled pass). The module docstring says when each runs.
    ``deadline_seconds`` bounds the wait for one result, ``check_timeout_seconds`` one check
    on one revision, and ``max_concurrency`` the checks this registry runs at once in the
    whole process (beyond it a check waits for a slot until its deadline). The
    ``UNTIL_CHANGED`` checks one revision needs run as a group, so their verdicts land in
    one record: slots for all of them are taken at once, or none. More of them than
    ``max_concurrency`` on every revision they may share (no ``applies``, ``namespaces``
    or ``entry_kinds`` of their own) is refused when they are registered; a larger group
    found at use is logged once and takes turns in every slot there is. ``exempt_kinds``
    and ``exempt`` keep entries out of every check on every trigger, and
    ``exempt_at_use`` only at use (:meth:`is_exempt`). ``clock`` is the runner's time, which
    confirmations are recorded at. :meth:`close` stops new checks; ``CayuApp.aclose`` calls
    it for a registry the app created.

    ``wrong`` is what happens to a revision a check found wrong, beside its flag:
    ``"propose"`` (the default) writes a verdict's correction as a proposal for review
    (``cayu.knowledge.corrections``) and, while it waits, shows the model the proposed
    text in place of the revision's, marked as unreviewed; a verdict without a correction
    only raises its flag. ``"withhold"`` writes no correction and lists the revision
    without its text until its flag is settled. ``show_proposed=False`` keeps writing the
    correction for review while showing every revision with an open flag a registered check
    raised as ``wrong="withhold"`` shows it, until the flag is settled; it is refused with
    ``wrong="withhold"``.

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

    ``ask_on_cannot_tell`` (off by default) asks a person when an agent's recheck that the
    model answered says it can't tell: one flag of reason ``RECHECK_CANNOT_TELL_REASON``
    on that revision, never asked again once a person answered it. What the model is shown
    stays ``unchecked``'s. It needs a notice store.

    ``ask_wait`` (unset by default) withholds a revision while that flag is open, for at
    most this long after it was raised, whatever ``unchecked`` says, and tells the model
    it may wait for the person (``cayu.tools.knowledge_review_wait``). It needs
    ``ask_on_cannot_tell``, and is refused with ``while_rechecking="proceed"``.
    """

    def __init__(
        self,
        checks: Iterable[KnowledgeCheck] = (),
        *,
        at_use: bool = True,
        unchecked: KnowledgeUncheckedDisplay = "mark",
        wrong: KnowledgeWrongHandling = "propose",
        show_proposed: bool = True,
        while_rechecking: KnowledgeWhileRechecking = "wait",
        fresh_for: KnowledgeCheckFreshness | None = None,
        plain_floor: timedelta = DEFAULT_PLAIN_FLOOR,
        recheck_floor: timedelta = DEFAULT_RECHECK_FLOOR,
        unwatched_floor: timedelta = DEFAULT_UNWATCHED_FLOOR,
        deadline_seconds: float = DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS,
        check_timeout_seconds: float = DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS,
        max_concurrency: int = DEFAULT_KNOWLEDGE_CHECK_CONCURRENCY,
        exempt_kinds: Iterable[str] = (),
        exempt: Callable[[KnowledgeEntry], bool] | None = None,
        exempt_at_use: Callable[[KnowledgeEntry], bool] | None = None,
        clock: Callable[[], datetime] | None = None,
        governance: KnowledgeGovernanceConfig | None = None,
        activation_policy: KnowledgeActivationPolicy | None = None,
        ask_on_cannot_tell: bool = False,
        ask_wait: timedelta | None = None,
    ) -> None:
        if type(at_use) is not bool:
            raise TypeError("at_use must be a bool.")
        if type(ask_on_cannot_tell) is not bool:
            raise TypeError("ask_on_cannot_tell must be a bool.")
        self.ask_on_cannot_tell = ask_on_cannot_tell
        if ask_wait is not None:
            # At most as long as sleep_until sleeps by default: the wait is such a sleep.
            from cayu.tools.sleep_until import DEFAULT_MAX_SLEEP

            if type(ask_wait) is not timedelta or not timedelta(0) < ask_wait <= DEFAULT_MAX_SLEEP:
                raise ValueError(
                    f"ask_wait must be a positive timedelta of {DEFAULT_MAX_SLEEP} or less."
                )
            if not ask_on_cannot_tell:
                raise ValueError("ask_wait waits for a person ask_on_cannot_tell asks; set it.")
            # Seals the reviews this registry hands out, until an app gives it its own key.
            self._review_key, self._review_keyring = secrets.token_bytes(32), False
        self.ask_wait = ask_wait
        if unchecked not in ("mark", "silent", "withhold"):
            raise ValueError("unchecked must be 'mark', 'silent' or 'withhold'.")
        if wrong not in ("propose", "correct", "withhold"):
            raise ValueError("wrong must be 'propose', 'correct' or 'withhold'.")
        if type(show_proposed) is not bool:
            raise TypeError("show_proposed must be a bool.")
        if not show_proposed and wrong == "withhold":
            raise ValueError(
                "show_proposed=False cannot be combined with wrong='withhold', which writes no "
                "correction."
            )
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
        self.show_proposed: bool = show_proposed
        self.while_rechecking = _while_rechecking(while_rechecking)
        _refuse_proceeding_withheld(unchecked, self.while_rechecking, ask_wait)
        self.fresh_for: KnowledgeCheckFreshness | None = (
            None if fresh_for is None else _freshness(fresh_for, "fresh_for")
        )
        self.plain_floor = _window_length(plain_floor, "plain_floor")
        self.recheck_floor = _window_length(recheck_floor, "recheck_floor")
        self.unwatched_floor = _window_length(unwatched_floor, "unwatched_floor")
        # Revisions whose plain checks just found nothing changed, in this process, by the
        # store and scope read through (``_reader_identity``): they spare the plain checks
        # for ``plain_floor`` where no confirmation was written (a recheck's confirmation
        # that stands isn't rewritten).
        self._watched_at: OrderedDict[tuple[_Here, KnowledgeRevisionRef], datetime] = OrderedDict()
        # Checks a withheld change is waiting on (_owe_watchers), by the same key: due on
        # the next use or pass, whatever their window or floor, until they judge it.
        self._owed: OrderedDict[tuple[_Here, KnowledgeRevisionRef], frozenset[str]] = OrderedDict()
        # The store's owed checks a member binding's own uses settled (_owe), by that
        # binding's key and check id: still owed for every other reader.
        self._owed_settled: OrderedDict[tuple[_Here, KnowledgeRevisionRef, str], None] = (
            OrderedDict()
        )
        # Per member binding (``_here``), the record its uses would have written had their
        # agent rechecks' verdicts been stored, and when (_keep_shadow, _shadowed).
        self._shadows: OrderedDict[
            tuple[_Here, KnowledgeRevisionRef], tuple[datetime, KnowledgeValidity]
        ] = OrderedDict()
        self._noisy_warned: set[tuple[str, str, str]] = set()
        self._group_warned = False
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
        # When an agent's recheck last ended a run the model answered without a verdict
        # of still correct or wrong, by the same key and bound (_recheck_held).
        self._inconclusive: OrderedDict[_RunKey, datetime] = OrderedDict()
        for check in checks:
            self.register(check)

    def _bind_application(
        self,
        keyring: Any,
        clock: Callable[[], datetime] | None,
        *,
        review_key: bytes | None = None,
    ) -> None:
        # The app's seal key and clock for ask_wait (``_review_wait.bind_application``).
        bind_application(self, keyring, clock, review_key=review_key)

    def register(self, check: KnowledgeCheck) -> KnowledgeCheck:
        """Add ``check``. Ids are unique, and each reason code belongs to one check."""

        if not isinstance(check, KnowledgeCheck):
            raise TypeError("check must be a KnowledgeCheck.")
        if check.id in self._checks:
            raise ValueError(f"A check with id {check.id!r} is already registered.")
        if check.while_rechecking is not None:
            _refuse_proceeding_withheld(self.unchecked, check.while_rechecking, self.ask_wait)
        for reason in check.reasons:
            if reason in self._owners:
                raise ValueError(
                    f"Reason {reason!r} belongs to both {self._owners[reason]!r} and {check.id!r}."
                )
        if RECHECK_CANNOT_TELL_REASON in check.reasons:
            raise ValueError(f"Reason {RECHECK_CANNOT_TELL_REASON!r} belongs to the registry.")
        # Rechecks that apply wherever their basis kinds do may all apply to one revision
        # (it can rest on an item of every kind), and run there as one group.
        everywhere = [
            known
            for known in [*self._checks.values(), check]
            if self._fresh_for(known) == UNTIL_CHANGED
            and known.applies is None
            and known.namespaces is None
            and known.entry_kinds is None
        ]
        if len(everywhere) > self.max_concurrency:
            raise ValueError(
                f"{len(everywhere)} until-changed checks may apply to one revision, where they "
                f"run together, but max_concurrency is {self.max_concurrency}: raise "
                "max_concurrency, or narrow where they apply."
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

    def agent_reasons(self) -> frozenset[str]:
        """The reasons agents' rechecks own: their flags' evidence was found by a model run
        with its own access."""

        return frozenset(
            reason for check in self.checks if _is_agent_recheck(check) for reason in check.reasons
        )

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
        if check.fresh_for is not None:
            return check.fresh_for
        agent = _is_agent_recheck(check)
        if self.fresh_for is not None and not (agent and self.fresh_for == EVERY_USE):
            return self.fresh_for
        return UNTIL_CHANGED if agent else EVERY_USE

    def _plain_default(self, check: KnowledgeCheck) -> bool:
        """Whether ``check`` runs on every use only by default, so the plain floors spare
        it: a plain check with no freshness of its own, in a registry with none."""

        return check.fresh_for is None and self.fresh_for is None and not _is_agent_recheck(check)

    def _until_changed(self, checks: Iterable[KnowledgeCheck]) -> list[KnowledgeCheck]:
        return [check for check in checks if self._fresh_for(check) == UNTIL_CHANGED]

    @staticmethod
    def _renewed_at(check: KnowledgeCheck, validity: KnowledgeValidity) -> datetime | None:
        """When ``check`` last found the revision still correct, as far as is recorded:
        its own renewal (``read_check_renewals``) or the real confirmation's time,
        whichever is later. Each check's freshness counts from this."""

        own = validity.renewed.get(check.id)
        confirmed = validity.last_confirmed_at
        if own is None or confirmed is None:
            return own or confirmed
        return max(own, confirmed)

    def _plain_renewed_at(
        self, applicable: Iterable[KnowledgeCheck], validity: KnowledgeValidity
    ) -> datetime | None:
        """When the plain checks on the default freshness were last all renewed: the
        earliest of their renewals, or the confirmation's time when none applies."""

        times = [
            self._renewed_at(check, validity) for check in applicable if self._plain_default(check)
        ]
        if not times:
            return validity.last_confirmed_at
        if any(at is None for at in times):
            return None
        return min(at for at in times if at is not None)

    def _windowed_renewed_at(
        self, windowed: Iterable[KnowledgeCheck], validity: KnowledgeValidity
    ) -> datetime | None:
        """When the checks with a window were last all renewed: the earliest of their
        renewals, as one window decision covers them."""

        times = [self._renewed_at(check, validity) for check in windowed]
        if not times or any(at is None for at in times):
            return None
        return min(at for at in times if at is not None)

    def _renewal_current(
        self, check: KnowledgeCheck, validity: KnowledgeValidity, now: datetime
    ) -> bool:
        """Whether ``check``'s recorded renewal is recent enough that a renewal with
        nothing changed needn't be written again: an hour for a plain check on the
        default freshness, ``CONFIRMATION_REWRITE_SECONDS`` for an explicit
        ``EVERY_USE``; a check with a window, or a recheck, records each run."""

        if self._plain_default(check):
            seconds = _PLAIN_REWRITE_SECONDS
        elif self._fresh_for(check) == EVERY_USE:
            seconds = CONFIRMATION_REWRITE_SECONDS
        else:
            return False
        return self._within(self._renewed_at(check, validity), timedelta(seconds=seconds), now)

    def _recently_watched(
        self,
        identity: _Here | None,
        ref: KnowledgeRevisionRef,
        renewed_at: datetime | None,
        floor: timedelta,
        now: datetime,
    ) -> bool:
        """Whether the plain checks were renewed within ``floor`` (``renewed_at``, from
        :meth:`_plain_renewed_at`), or found nothing changed within it in this process,
        read through the store and scope ``identity`` names (``_reader_identity``)."""

        if self._within(renewed_at, floor, now):
            return True
        self._purge_freed()
        if identity is None:
            return False
        if len(identity) == 3 and self._recently_watched(identity[:2], ref, None, floor, now):
            return True
        key = (identity, ref)
        seen = self._watched_at.get(key)
        if seen is None:
            return False
        if not self._within(seen, floor, now):
            del self._watched_at[key]
            return False
        return True

    def _owed_checks(self, identity: _Here | None, ref: KnowledgeRevisionRef) -> frozenset[str]:
        """The checks a withheld change on ``ref`` waits on, read through ``identity``;
        under a member binding, what its own uses owe and the store's but those its own
        uses settled."""

        self._purge_freed()
        if identity is None:
            return frozenset()
        own = self._owed.get((identity, ref), frozenset())
        if len(identity) == 2:
            return own
        shared = self._owed.get((identity[:2], ref), frozenset())
        return own | {c for c in shared if (identity, ref, c) not in self._owed_settled}

    def _owe(
        self,
        identity: _Here | None,
        ref: KnowledgeRevisionRef,
        owed: Iterable[str],
        settled: Iterable[str],
    ) -> None:
        """Make ``owed`` due on ``ref`` and drop ``settled`` (those that judged it). A
        member binding's uses owe only for that binding, and settle the store's owed
        checks for it alone; a check owed again, or settled, for every reader is owed
        again for every binding."""

        self._purge_freed()
        if identity is None:
            return
        key = (identity, ref)
        owed, settled = frozenset(owed), frozenset(settled)
        before = self._owed.get(key, frozenset())
        now_owed = (before - settled) | owed
        marks = self._owed_settled
        if len(identity) == 2:
            dropped = owed | (before - now_owed)
            for mark in [m for m in marks if m[0][:2] == identity and m[1] == ref]:
                if mark[2] in dropped:
                    del marks[mark]
        else:
            for check_id in (self._owed.get((identity[:2], ref), frozenset()) & settled) - owed:
                marks[(identity, ref, check_id)] = None
                marks.move_to_end((identity, ref, check_id))
            while len(marks) > MAX_REMEMBERED_WATCHED:
                marks.popitem(last=False)
        if not now_owed:
            self._owed.pop(key, None)
            return
        self._owed[key] = now_owed
        self._owed.move_to_end(key)
        while len(self._owed) > MAX_REMEMBERED_WATCHED:
            self._owed.popitem(last=False)

    def _shadowed(
        self,
        here: _Here | None,
        ref: KnowledgeRevisionRef,
        validity: KnowledgeValidity,
        now: datetime,
    ) -> KnowledgeValidity:
        """The validity a use decides with: ``validity`` as stored, but under a member
        binding merged with that binding's shadow of the record (_keep_shadow,
        _merged_record) for at most ``_UNWATCHED_FLOOR_SCHEDULED``."""

        self._purge_freed()
        if here is None or len(here) == 2:
            return validity
        key = (here, ref)
        found = self._shadows.get(key)
        if found is None:
            return validity
        if not self._within(found[0], _UNWATCHED_FLOOR_SCHEDULED, now):
            del self._shadows[key]
            return validity
        self._shadows.move_to_end(key)
        return _merged_record(validity, found[1])

    def _keep_shadow(
        self,
        here: _Here,
        ref: KnowledgeRevisionRef,
        shadow: KnowledgeValidity,
        at: datetime,
        rechecked: bool,
    ) -> None:
        """Keep ``shadow`` for ``here``, merged with the one kept before (a run left in the
        background may end after a later use kept a newer one); its ceiling counts from
        the latest use in which an agent's recheck judged the revision (``rechecked``)."""

        self._purge_freed()
        before = self._shadows.get((here, ref))
        if before is None:
            kept = (at, shadow)
        else:
            since = max(at, before[0]) if rechecked else before[0]
            kept = (since, _merged_record(before[1], shadow))
        self._shadows[(here, ref)] = kept
        self._shadows.move_to_end((here, ref))
        while len(self._shadows) > MAX_REMEMBERED_SESSION_VERDICTS:
            self._shadows.popitem(last=False)

    def _watched_now(self, identity: _Here, ref: KnowledgeRevisionRef, now: datetime) -> None:
        self._purge_freed()
        key = (identity, ref)
        self._watched_at[key] = now
        self._watched_at.move_to_end(key)
        while len(self._watched_at) > MAX_REMEMBERED_WATCHED:
            self._watched_at.popitem(last=False)

    def _recheck_standing(
        self,
        check: KnowledgeCheck,
        validity: KnowledgeValidity,
        *,
        refreshed: Mapping[tuple[str, str], str | None],
        news: bool,
        shown_wrong: bool,
        recent: bool,
        not_run: Sequence[KnowledgeCheck],
        trigger: KnowledgeCheckTrigger,
        now: datetime,
    ) -> Literal["run", "stands", "spared", "held"]:
        """The one decision for an ``UNTIL_CHANGED`` check without a flag of its own on
        the revision, at use and on a scheduled pass alike. ``shown_wrong``: a plain
        check's open, unacknowledged flag in the notice store is shown (or found again
        with nothing new); a recheck could neither clear it nor confirm the revision,
        whatever changed, so none is paid for until that flag is settled. With no notice
        store nothing settles a flag, so the caller never passes it. Otherwise
        :meth:`_until_changed_standing`."""

        if shown_wrong and not news:
            return "spared"
        return self._until_changed_standing(
            check,
            validity,
            refreshed=refreshed,
            news=news,
            recent=recent,
            not_run=not_run,
            trigger=trigger,
            now=now,
        )

    def _until_changed_standing(
        self,
        check: KnowledgeCheck,
        validity: KnowledgeValidity,
        *,
        refreshed: Mapping[tuple[str, str], str | None],
        news: bool,
        recent: bool,
        not_run: Sequence[KnowledgeCheck] = (),
        trigger: KnowledgeCheckTrigger,
        now: datetime,
    ) -> Literal["run", "stands", "spared", "held"]:
        """Whether an ``UNTIL_CHANGED`` check without a flag of its own on the revision
        runs, from what the plain checks that ran just now found: ``refreshed``, the
        fingerprints they refreshed while finding it still correct, ``news``, whether any
        of them found it wrong anew or ran and couldn't tell, and ``not_run``, those that
        never ran (no slot, out of time).

        ``"stands"``: the revision is confirmed, nothing is new, and every fingerprinted
        item the check looks at (its ``basis_kinds``) was refreshed just now to the
        fingerprint recorded; that counts as the check saying still correct. Positive
        evidence only: a plain check that passed without refreshing an item shows nothing
        about it, and the revision is then unwatched for this check.
        ``"spared"``: it doesn't run and doesn't count toward a new confirmation, so the
        time isn't reset: the revision was confirmed (or watched) within the plain floor
        (``recent``); a plain check covering an item it lacks evidence for never ran, so
        nothing is known either way; or the stored confirmation is younger than
        ``recheck_floor``, or, unwatched, younger than the unwatched floor.
        ``"held"``: something changed, but the last recheck is younger than
        ``recheck_floor``; it doesn't run, and at use the revision is marked not checked.
        At use, the session's own verdict is looked at before this."""

        confirmed_at = self._renewed_at(check, validity)
        if confirmed_at is None:
            return "run"
        items = [
            item
            for item in validity.basis
            if item.fingerprint is not None
            and (check.basis_kinds is None or item.kind in check.basis_kinds)
        ]
        keys = [(item.kind, item.reference) for item in items]
        changed = news or any(
            key in refreshed and refreshed[key] != item.fingerprint
            for key, item in zip(keys, items, strict=True)
        )
        if recent and not changed:
            # A change an explicit EVERY_USE check saw within the floor still counts.
            return "spared"
        if not changed:
            unseen = [item for item, key in zip(items, keys, strict=True) if key not in refreshed]
            if items and not unseen:
                return "stands"
            if any(
                plain.basis_kinds is None or item.kind in plain.basis_kinds
                for item in unseen
                for plain in not_run
            ):
                return "spared"
        if self._within(confirmed_at, self.recheck_floor, now):
            return "held" if changed else "spared"
        if changed:
            return "run"
        floor = (
            self.unwatched_floor
            if trigger == "at_use" and _runs_at_use(check)
            else _UNWATCHED_FLOOR_SCHEDULED
        )
        return "spared" if self._within(confirmed_at, floor, now) else "run"

    def _warn_if_noisy(
        self,
        validity: KnowledgeValidity,
        verdicts: Iterable[KnowledgeCheckVerdict],
        now: datetime,
    ) -> None:
        """Log once per item when a fingerprint changed since a confirmation only minutes
        old: a source whose fingerprint changes on every read (a timestamped hash) makes
        every use look like a change."""

        last = validity.last_confirmed_at
        if last is None or now - min(last, now) >= timedelta(seconds=NOISY_FINGERPRINT_SECONDS):
            return
        stored = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
        for verdict in verdicts:
            if verdict.outcome != "still_correct":
                continue
            for refresh in verdict.refreshed:
                key = (refresh.kind, refresh.reference)
                if key not in stored or stored[key] in (None, refresh.fingerprint):
                    continue
                warned = (validity.entry_id, refresh.kind, refresh.reference)
                if warned in self._noisy_warned:
                    continue
                if len(self._noisy_warned) < MAX_REMEMBERED_WATCHED:
                    self._noisy_warned.add(warned)
                _LOG.warning(
                    "The fingerprint of %s %r under %s changed again within %d minutes of "
                    "a confirmation. If it changes without the source changing, each use "
                    "looks like a change, and rechecks run again once recheck_floor has passed.",
                    refresh.kind,
                    refresh.reference,
                    validity.entry_id,
                    int(NOISY_FINGERPRINT_SECONDS // 60),
                )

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

    def _claim(self, keys: Iterable[_RunKey | None]) -> Callable[[], None] | None:
        """Like :meth:`_fly` for every key at once, but ``None`` when a run of any of them
        is in flight already: a group in flight counts for every check in it. A run with
        no key is never found in flight."""

        counted = [key for key in keys if key is not None]
        with self._flight_lock:
            if any(self._in_flight[key] for key in counted):
                return None
            for key in counted:
                self._in_flight[key] += 1

        def land() -> None:
            for key in counted:
                self._land(key)

        return land

    def _group_slots(self, size: int, scheduled: bool) -> int:
        """The slots a group of ``size`` checks takes together: one each, or, when there
        aren't that many, every slot there is (the scheduled share for scheduled work), in
        which its checks take turns. A group larger than ``max_concurrency`` is a
        configuration registration couldn't refuse; it is logged once."""

        limit = self._scheduled_slots.limit if scheduled else self.max_concurrency
        if size <= limit:
            return size
        if size > self.max_concurrency and not self._group_warned:
            self._group_warned = True
            _LOG.warning(
                "%d knowledge checks run together on one revision, more than max_concurrency "
                "(%d): they take turns in the slots there are, so each waits longer.",
                size,
                self.max_concurrency,
            )
        return limit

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
        for watched in [key for key in self._watched_at if not STORE_TOKENS.live(key[0][0])]:
            del self._watched_at[watched]
        for owed in [key for key in self._owed if not STORE_TOKENS.live(key[0][0])]:
            del self._owed[owed]
        for mark in [key for key in self._owed_settled if not STORE_TOKENS.live(key[0][0])]:
            del self._owed_settled[mark]
        for shadow in [key for key in self._shadows if not STORE_TOKENS.live(key[0][0])]:
            del self._shadows[shadow]
        for key in [key for key in self._inconclusive if not STORE_TOKENS.live(_token_of(key))]:
            del self._inconclusive[key]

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

    def _recheck_held(
        self, check: KnowledgeCheck, ref: KnowledgeRevisionRef, reader: Any, now: datetime
    ) -> bool:
        """The one rule for an agent's recheck whose run said neither still correct nor
        wrong: whether ``check`` on ``ref``, read through ``reader``'s store and scope, is
        held, because a run of it in this process that the model answered ended can't
        tell, failed or timed out within ``recheck_floor`` of ``now`` (:meth:`_note_recheck`).
        Such a run writes no confirmation, so without this every new session would pay
        for another. It holds in every session under the same member binding (or none,
        ``_run_key``), whatever changed meanwhile, and wins
        over a change owed to the check; the caller marks the revision not checked, as
        for a change the floor holds, after the flag gate. Past the floor the recheck
        runs as it otherwise would. An explicit ``EVERY_USE`` runs on every use, as the
        application asked, and any other check is never held here either."""

        if not self._holds(check):
            return False
        self._purge_freed()
        key = _run_key(check, ref, reader)
        at = None if key is None else self._inconclusive.get(key)
        if key is None or at is None:
            return False
        if not self._within(at, self.recheck_floor, now):
            del self._inconclusive[key]
            return False
        return True

    def _holds(self, check: KnowledgeCheck) -> bool:
        """Whether :meth:`_recheck_held` applies to ``check``: an agent's recheck that
        doesn't run on every use by its own explicit ``fresh_for``."""

        return _is_agent_recheck(check) and self._fresh_for(check) != EVERY_USE

    def _note_recheck(
        self,
        check: KnowledgeCheck,
        subject: KnowledgeCheckSubject,
        reader: Any,
        verdict: KnowledgeCheckVerdict | None,
        *,
        began: bool,
    ) -> None:
        """What a started run of an agent's recheck leaves for :meth:`_recheck_held`: a
        verdict of still correct or wrong forgets any hold; otherwise (can't tell, failed,
        timed out, or cancelled, ``None``) the hold counts from the runner's time now, as
        the run ends, but only when the model answered it (``began``): one refused before
        that, cut off before any output, or never given its turn holds nothing."""

        if not self._holds(check):
            return
        self._purge_freed()
        key = _run_key(check, subject.ref, reader)
        if key is None:
            return
        if verdict is not None and verdict.outcome != "cannot_tell":
            self._inconclusive.pop(key, None)
            return
        if not began:
            return
        # Now, not the use's or pass's time: a pass reaches some entries long after it began.
        self._inconclusive[key] = self.now()
        self._inconclusive.move_to_end(key)
        while len(self._inconclusive) > MAX_REMEMBERED_SESSION_VERDICTS:
            self._inconclusive.popitem(last=False)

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
        return [check for check in checks if isinstance(self._fresh_for(check), timedelta)]

    def _window(self, applicable: Iterable[KnowledgeCheck]) -> timedelta | None:
        """How long a revision these checks apply to stays fresh: the shortest window
        among those that have one (``EVERY_USE`` checks run each time on their own, and
        ``UNTIL_CHANGED`` ones when it changed), or ``None`` when none has one."""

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
        basis: _BasisSeen | None = None,
        *,
        reader: Any,
    ) -> _Remembered | None:
        """This session's verdict, while it is younger than the revision's window; for an
        ``UNTIL_CHANGED`` check, while what the revision rests on is as it was then
        (``basis``, the fingerprints seen now) and for at most a day."""

        self._purge_freed()
        run = _run_key(check, ref, reader)
        until_changed = self._fresh_for(check) == UNTIL_CHANGED
        if session_id is None or run is None or (window is None and not until_changed):
            return None
        key = (session_id, run)
        found = self._session_verdicts.get(key)
        if found is None:
            return None
        # Sessions can run for months: an UNTIL_CHANGED verdict also lapses after a day,
        # the same ceiling a recheck that doesn't run at use has.
        # A wrong one lapses after an hour, as a wrong verdict a recheck left running keeps.
        if (
            (
                found.basis != basis
                or not self._within(found.at, _UNWATCHED_FLOOR_SCHEDULED, now)
                or (found.flag is not None and not self._within(found.at, _KEPT_WRONG_FOR, now))
            )
            if until_changed
            else not self._within(found.at, window, now)
        ):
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


#: The fingerprints of what a revision rests on, by kind and reference, as one use saw them.
_BasisSeen = tuple[tuple[tuple[str, str], str | None], ...]


@dataclass(frozen=True)
class _Remembered:
    #: When the check gave the verdict.
    at: datetime
    #: The flag a wrong verdict raised (or would have, without a notice store).
    flag: KnowledgeFlag | None = None
    #: For an ``UNTIL_CHANGED`` check, the fingerprints the verdict was given with.
    basis: _BasisSeen | None = None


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

    async def get_entries(self, entry_ids: Sequence[str]) -> dict[str, KnowledgeEntry]:
        return await current_knowledge_entries(self._store, entry_ids, access_scope=self._scope)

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

    async def read_check_renewals(self, entry_id: str, *, revision: int | None = None) -> Any:
        read = getattr(self._store, "read_check_renewals", None)
        if not callable(read):
            return {}
        return await read(entry_id, revision=revision, access_scope=self._scope)

    async def record_check_renewals(self, entry_id: str, **kwargs: Any) -> Any:
        record = getattr(self._store, "record_check_renewals", None)
        if not callable(record):
            raise NotImplementedError("This knowledge store doesn't record check renewals.")
        return await record(entry_id, access_scope=self._scope, **kwargs)

    async def read_evidence(self, entry_id: str, **kwargs: Any) -> Any:
        return await self._store.read_evidence(entry_id, access_scope=self._scope, **kwargs)

    async def create_entry(self, entry: Any, chunks: Any = None, **written: Any) -> Any:
        return await self._store.create_entry(entry, chunks, access_scope=self._scope, **written)

    async def append_entry_revision(
        self,
        entry: Any,
        chunks: Any = None,
        *,
        expected_revision: int,
        expected_sha256: str | None = None,
        evidence: Any = None,
        **_: Any,
    ) -> Any:
        # Only a check's correction (published or proposed) is written this way, in this scope.
        return await self._store.append_entry_revision(
            entry,
            chunks,
            expected_revision=expected_revision,
            evidence=evidence,
            access_scope=self._scope,
            **({} if expected_sha256 is None else {"expected_sha256": expected_sha256}),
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
    few at once while its checks run outside it. Every current entry read through it, and
    every revision published, is added to ``facts``, whatever becomes of the check."""

    def __init__(
        self,
        knowledge: Any,
        limit: asyncio.Semaphore,
        raises: asyncio.Semaphore,
        facts: KnowledgeAtUseVerdicts,
    ) -> None:
        self._knowledge = knowledge
        self._limit = limit
        self._raises = raises
        self._facts = facts

    async def read_store_identity(self) -> str:
        async with self._limit:
            identity = await knowledge_reader_store_id(self._knowledge, strict=True)
        if identity is None:
            raise NotImplementedError("This knowledge store has no store identity.")
        return identity

    def turn(self) -> asyncio.Semaphore:
        """The turns a flag the result raises takes: a limit of its own, as wide as
        ``limit``, so a slow notice store never holds up the result's knowledge-store
        calls. Held around that write only, never while a check runs."""

        return self._raises

    async def get_entry(self, entry_id: str, **kwargs: Any) -> Any:
        async with self._limit:
            if kwargs:
                # An older revision, say: not the entry as it is now.
                return await self._knowledge.get_entry(entry_id, **kwargs)
            async with self._facts.reading([entry_id]) as found:
                entry = await self._knowledge.get_entry(entry_id)
                if isinstance(entry, KnowledgeEntry) and entry.id == entry_id:
                    found[entry_id] = entry
            return entry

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

    async def read_check_renewals(self, entry_id: str, **kwargs: Any) -> Any:
        read = getattr(self._knowledge, "read_check_renewals", None)
        if not callable(read):
            return {}
        async with self._limit:
            return await read(entry_id, **kwargs)

    async def record_check_renewals(self, entry_id: str, **kwargs: Any) -> Any:
        record = getattr(self._knowledge, "record_check_renewals", None)
        if not callable(record):
            raise NotImplementedError("This knowledge store doesn't record check renewals.")
        async with self._limit:
            return await record(entry_id, **kwargs)

    async def read_evidence(self, entry_id: str, **kwargs: Any) -> Any:
        async with self._limit:
            return await self._knowledge.read_evidence(entry_id, **kwargs)

    async def create_entry(self, entry: Any, chunks: Any = None, **written: Any) -> Any:
        async with self._limit:
            return await self._knowledge.create_entry(entry, chunks, **written)

    async def append_entry_revision(
        self,
        entry: Any,
        chunks: Any = None,
        *,
        expected_revision: int,
        expected_sha256: str | None = None,
        evidence: Any = None,
        **_: Any,
    ) -> Any:
        async with self._limit:
            saved = await self._knowledge.append_entry_revision(
                entry,
                chunks,
                expected_revision=expected_revision,
                evidence=evidence,
                **({} if expected_sha256 is None else {"expected_sha256": expected_sha256}),
            )
        if isinstance(saved, KnowledgeEntry):
            self._facts.entries[saved.id] = saved
        return saved

    def bound_access_scope(self) -> Any:
        bound = getattr(self._knowledge, "bound_access_scope", None)
        return bound() if callable(bound) else None

    def _review_reader(self) -> Callable[[str], Awaitable[Any]] | None:
        read = getattr(self._knowledge, "get_review_entry", None)
        if callable(read):
            return read
        from cayu.knowledge.base import KnowledgeStore

        if isinstance(self._knowledge, KnowledgeStore):
            scope = self._knowledge.bound_access_scope()
            if isinstance(scope, KnowledgeAccessScope):
                review_scope = knowledge_review_scope(scope)
                return functools.partial(self._knowledge.get_entry, access_scope=review_scope)
        return None

    def _can_review_read(self) -> bool:
        return self._review_reader() is not None

    async def get_review_entry(self, entry_id: str) -> Any:
        read = self._review_reader()
        if read is None:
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


def _is_agent_recheck(check: KnowledgeCheck) -> bool:
    # Imported here: the agent checks build on this module.
    from cayu.knowledge.agent_checks import AgentRecheck

    return isinstance(check.run, AgentRecheck)


def _runs_at_use(check: KnowledgeCheck) -> bool:
    """Whether ``check`` can judge a revision at use: an agent's recheck the application
    didn't turn on at use counts as can't tell there without starting a run."""

    return not _is_agent_recheck(check) or getattr(check.run, "at_use", None) is not None


def _basis_seen(
    validity: KnowledgeValidity, verdicts: Iterable[KnowledgeCheckVerdict] = ()
) -> _BasisSeen:
    """The fingerprints of what the revision rests on: as last confirmed, with those the
    still-correct ``verdicts`` refreshed just now in their place."""

    seen = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
    for key, fingerprint in _refreshed_now(verdicts).items():
        if key in seen:
            seen[key] = fingerprint
    return tuple(sorted(seen.items(), key=lambda item: item[0]))


async def _call(check: KnowledgeCheck, subject: KnowledgeCheckSubject) -> Any:
    result = check.run(subject)
    if inspect.isawaitable(result):
        result = await result
    return result


def _finished(release: Callable[[], None], check_id: str, task: asyncio.Task[Any]) -> None:
    """A check's task ended, however late: give its slot back (``release``) and consume
    its outcome. A check its result had stopped waiting for that then failed is logged,
    as nothing else will see it."""

    release()
    if task.cancelled():
        return
    error = task.exception()
    if error is not None and task in _ABANDONED:
        _LOG.warning(
            "Knowledge check %r failed after its result stopped waiting: %s",
            check_id,
            type(error).__name__,
        )


@contextlib.asynccontextmanager
async def _take_turn(turn: asyncio.Semaphore | None, until: float) -> AsyncIterator[bool]:
    """Take one turn from ``turn`` before ``until`` (loop time), yielding whether it was
    taken. With no ``turn`` (``None``) yields ``True`` at once."""

    if turn is None:
        yield True
        return
    loop = asyncio.get_running_loop()
    if until - loop.time() < MIN_KNOWLEDGE_CHECK_SECONDS:
        yield False
        return
    acquired = False
    try:
        try:
            async with asyncio.timeout_at(until - MIN_KNOWLEDGE_CHECK_SECONDS):
                await turn.acquire()
                acquired = True
        except TimeoutError:
            pass
        if acquired and until - loop.time() < MIN_KNOWLEDGE_CHECK_SECONDS:
            turn.release()
            acquired = False
        yield acquired
    finally:
        if acquired:
            turn.release()


async def _run_group(
    checks: KnowledgeChecks,
    group: Sequence[KnowledgeCheck],
    subject: KnowledgeCheckSubject,
    *,
    reader: Any,
    deadline: float | None = None,
    wait_until: float | None = None,
    turns: asyncio.Semaphore | None = None,
    refused: list[str] | None = None,
) -> list[KnowledgeCheckVerdict]:
    """The verdicts of ``group`` on ``subject``, run together: slots for all of them are
    taken at once (:meth:`KnowledgeChecks._group_slots`), or none, and then each is
    can't tell without having run. Each is can't tell, logged, when it fails, times out,
    returns something else or names a reason it doesn't own.

    At use (``deadline`` given, loop time) it waits for a turn and the slots until the
    deadline. Scheduled (no ``deadline``) it first takes as many of the scheduled slots,
    at most half of all, then shared ones, waiting at most
    ``SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS`` and never past ``wait_until``. Each
    check's own timeout starts when it gets its turn in the slots (at once, unless the
    group takes turns in fewer slots than checks), cut at use to what is left before
    ``deadline``; with less than
    ``MIN_KNOWLEDGE_CHECK_SECONDS`` left then, the slots go back and none is started.
    Each runs as a task, and the slots come back as the tasks end, so a check that
    ignores cancellation keeps its slot, and shows in ``health().running``, until it does.

    At use, a check with its own ``at_use_wait_seconds`` has that long from when the
    result's checks started in place of the registry's ``deadline_seconds``, and its
    group takes scheduled slots first, as scheduled work does, so checks that take that
    long hold at most the scheduled share and the other checks at use find room. Such a
    group takes none of the result's ``turns`` and waits directly on the scheduled slots;
    any other takes one from ``turns``.
    """

    loop = asyncio.get_running_loop()
    scheduled = deadline is None
    if deadline is not None:
        deadline += max(
            0.0
            if check.at_use_wait_seconds is None
            else check.at_use_wait_seconds - checks.deadline_seconds
            for check in group
        )
    # Scheduled work, and checks allowed to wait longer at use, share the scheduled slots.
    share = scheduled or any(check.at_use_wait_seconds is not None for check in group)
    until = loop.time() + SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS if scheduled else deadline
    assert until is not None
    if wait_until is not None:
        until = min(until, wait_until)
    size = checks._group_slots(len(group), share)
    turn = turns if scheduled or not share else None
    names = ", ".join(repr(check.id) for check in group)
    async with _take_turn(turn, until) as took:
        got = await _take_slots(checks, share, until, size) if took else False
        left = None if deadline is None else deadline - loop.time()
        if got and left is not None and left < MIN_KNOWLEDGE_CHECK_SECONDS:
            _give_slots(checks, share, size)
            got = False
        if not got:
            # Only the scheduled pass that passed the list hears of it.
            if refused is not None:
                refused.append(subject.entry.id)
            _LOG.warning(
                "Knowledge check %s got no slot before its deadline on %s@%d.",
                names,
                subject.entry.id,
                subject.entry.revision,
            )
            return [_NOT_RUN] * len(group)
        # Each check's own timeout starts with its turn (_verdict); until then the group
        # is bounded by the deadline at use, or by its checks' timeouts run back to back.
        ends = loop.time() + (
            sum(checks._timeout(check) for check in group) if left is None else left
        )
        started = _launch(checks, group, subject, share, size, ends)
        landings = [checks._fly(_run_key(check, subject.ref, reader)) for check in group]
        try:
            return list(
                await asyncio.gather(
                    *(_verdict(checks, run, subject, reader=reader) for run in started)
                )
            )
        finally:
            for landed in landings:
                landed()


class _ModelRun:
    """Whether the model answered the check started in one task: an agent's recheck says
    so through :func:`_model_run_marker` at the first output of its run. ``settled`` is
    the verdict the run already has while it still works out who its evidence is for: a
    caller whose time runs out takes it rather than losing it (:func:`_outcome`)."""

    __slots__ = ("asks", "began", "settled")

    def __init__(self, asks: bool = False) -> None:
        self.began = False
        self.settled: KnowledgeCheckVerdict | None = None
        # Whether the registry asks a person on can't tell, so the recheck says why.
        self.asks = asks

    def __call__(self) -> None:
        self.began = True


_MODEL_RUN: ContextVar[_ModelRun | None] = ContextVar("cayu_knowledge_model_run", default=None)


def _model_run_holder() -> _ModelRun | None:
    """The check run an agent's recheck runs for here (:func:`_launch`), if any."""

    return _MODEL_RUN.get()


def _model_run_marker() -> Callable[[], None]:
    """What an agent's recheck calls when the model answers its run, to tell the check run
    that called it (:func:`_launch`); outside one it does nothing."""

    marker = _MODEL_RUN.get()
    return _nothing if marker is None else marker


class _Started(NamedTuple):
    """A check started in its group's slots: its task, when it got its turn there (loop
    time, set then), the group's bound on it (loop time), and whether it began a model
    run."""

    check: KnowledgeCheck
    task: asyncio.Task[Any]
    begun: asyncio.Future[float]
    ends: float
    model_run: _ModelRun


def _launch(
    checks: KnowledgeChecks,
    group: Sequence[KnowledgeCheck],
    subject: KnowledgeCheckSubject,
    scheduled: bool,
    size: int,
    ends: float,
) -> list[_Started]:
    """Start ``group`` on ``subject`` as tasks in the ``size`` slots already taken for
    it, each check taking its turn at one, within ``ends``. A slot goes back as soon as
    fewer of the group's tasks are left than slots held, so none is held for nothing."""

    turn = asyncio.Semaphore(size)
    held = {"slots": size, "left": len(group)}

    def ended() -> None:
        held["left"] -= 1
        if held["slots"] > held["left"]:
            held["slots"] -= 1
            _give_slots(checks, scheduled)

    loop = asyncio.get_running_loop()

    async def call(check: KnowledgeCheck, begun: asyncio.Future[float], run: _ModelRun) -> Any:
        async with turn:
            begun.set_result(loop.time())
            # The task's own context: only this check's run is told of its model run.
            _MODEL_RUN.set(run)
            return await _call(check, subject)

    started = []
    for check in group:
        begun: asyncio.Future[float] = loop.create_future()
        model_run = _ModelRun(checks.ask_on_cannot_tell)
        task = loop.create_task(call(check, begun, model_run))
        task.add_done_callback(functools.partial(_finished, ended, check.id))
        started.append(_Started(check, task, begun, ends, model_run))
    return started


def _abandon(task: asyncio.Task[Any]) -> None:
    cancel_once(task)
    _ABANDONED.add(task)
    task.add_done_callback(_ABANDONED.discard)


async def _verdict(
    checks: KnowledgeChecks, run: _Started, subject: KnowledgeCheckSubject, *, reader: Any
) -> KnowledgeCheckVerdict:
    """The verdict of a started check (:func:`_outcome`). However it ends, cancelled
    included, an agent's recheck notes it for the next ones, by the store and scope
    ``reader`` reads through (:meth:`KnowledgeChecks._note_recheck`)."""

    verdict: KnowledgeCheckVerdict | None = None
    try:
        verdict = await _outcome(checks, run, subject)
        return verdict
    finally:
        # A run cut off once its verdict was in still found what it found: no hold.
        found = verdict if verdict is not None else run.model_run.settled
        checks._note_recheck(run.check, subject, reader, found, began=run.model_run.began)


async def _outcome(
    checks: KnowledgeChecks, run: _Started, subject: KnowledgeCheckSubject
) -> KnowledgeCheckVerdict:
    """The verdict of a started check; can't tell, logged, when it times out, fails,
    returns something else or names a reason it doesn't own. Its own timeout starts when
    it gets its turn in the group's slots, never past the group's bound (``run.ends``,
    loop time). The task is cancelled and not waited for once its time is up."""

    check, task, begun, ends, _ = run
    loop = asyncio.get_running_loop()
    try:
        if not begun.done():
            await asyncio.wait(
                {begun, task}, timeout=ends - loop.time(), return_when=asyncio.FIRST_COMPLETED
            )
        if begun.done():
            ends = min(ends, begun.result() + checks._timeout(check))
        done, _ = await asyncio.wait({task}, timeout=ends - loop.time())
    except asyncio.CancelledError:
        _abandon(task)
        raise
    if not done and run.model_run.settled is not None:
        # The verdict was in; only who its evidence is for was still being worked out.
        _abandon(task)
        verdict: Any = run.model_run.settled
    elif not done:
        _abandon(task)
        _LOG.warning(
            "Knowledge check %r timed out while running on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
        )
        return _NOT_RUN
    elif task.cancelled() or task.exception() is not None:
        _LOG.error(
            "Knowledge check %r failed on %s@%d.",
            check.id,
            subject.entry.id,
            subject.entry.revision,
            exc_info=None if task.cancelled() else task.exception(),
        )
        return CANNOT_TELL
    else:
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


async def _take_slots(
    checks: KnowledgeChecks, scheduled: bool, until: float, count: int = 1
) -> bool:
    """Take ``count`` shared slots, and first as many scheduled ones for scheduled work,
    waiting no later than ``until`` (loop time). Always in that order, and scheduled slots
    taken are given back on every path that ends without both."""

    loop = asyncio.get_running_loop()

    def left() -> float:
        return until - loop.time()

    if left() < MIN_KNOWLEDGE_CHECK_SECONDS:
        return False
    if not scheduled:
        return await checks._slots.acquire(left(), count)
    if not await checks._scheduled_slots.acquire(left(), count):
        return False
    try:
        if await checks._slots.acquire(left(), count):
            return True
    except BaseException:
        checks._scheduled_slots.release(count)
        raise
    checks._scheduled_slots.release(count)
    return False


def _try_slots(checks: KnowledgeChecks, scheduled: bool, count: int) -> bool:
    """Take ``count`` slots as :func:`_take_slots` does, but only if they are free now."""

    if scheduled and not checks._scheduled_slots.try_acquire(count):
        return False
    if checks._slots.try_acquire(count):
        return True
    if scheduled:
        checks._scheduled_slots.release(count)
    return False


def _give_slots(checks: KnowledgeChecks, scheduled: bool, count: int = 1) -> None:
    checks._slots.release(count)
    if scheduled:
        checks._scheduled_slots.release(count)


def _groups(
    checks: KnowledgeChecks, to_run: Sequence[KnowledgeCheck]
) -> list[list[KnowledgeCheck]]:
    """``to_run`` as the groups that take their slots together: its ``UNTIL_CHANGED``
    checks as one, so their verdicts land in one record, and each other check alone."""

    grouped = checks._until_changed(to_run)
    groups = [[check] for check in to_run if check not in grouped]
    if grouped:
        groups.append(grouped)
    return groups


async def _run_checks(
    checks: KnowledgeChecks,
    to_run: Sequence[KnowledgeCheck],
    subject: KnowledgeCheckSubject,
    *,
    reader: Any,
    deadline: float | None = None,
    wait_until: float | None = None,
    turns: asyncio.Semaphore | None = None,
    refused: list[str] | None = None,
) -> list[KnowledgeCheckVerdict]:
    """Run ``to_run`` on ``subject`` together, in ``to_run``'s order: its ``UNTIL_CHANGED``
    checks as one group, each other check on its own (:func:`_run_group`). ``turns`` is
    the result's or pass's own cap on its groups waiting for or holding slots, so at most
    that many of them wait on the shared slots at once. ``reader`` is what the caller
    reads and records through, which says which runs are the same work.

    At use, a group with a check with its own ``at_use_wait_seconds`` takes no turn and
    waits directly on the scheduled slots: the scheduled slots bound how many run and wake
    only eligible waiters up to the free slots, so slow rechecks neither use up the turns
    plain checks need nor head-of-line block smaller groups."""

    groups = _groups(checks, to_run)
    found = await asyncio.gather(
        *(
            _run_group(
                checks,
                group,
                subject,
                reader=reader,
                deadline=deadline,
                wait_until=wait_until,
                turns=turns,
                refused=refused,
            )
            for group in groups
        )
    )
    verdicts = {
        check.id: verdict
        for group, listed in zip(groups, found, strict=True)
        for check, verdict in zip(group, listed, strict=True)
    }
    return [verdicts[check.id] for check in to_run]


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
        audience=verdict.audience,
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
    rewrite_seconds: float = CONFIRMATION_REWRITE_SECONDS,
    confirmed_by: KnowledgeConfirmer | None = None,
    confirmed_at: datetime | None = None,
) -> KnowledgeConfirmation | None:
    """Record that the checks found ``validity``'s revision still correct.

    For a revision only ``EVERY_USE`` checks apply to (which nothing ever counts as fresh,
    so a confirmation can't make a check be skipped), a write that would change nothing
    that matters is left out: one confirmed less than ``rewrite_seconds`` ago
    (``CONFIRMATION_REWRITE_SECONDS``, or an hour for plain checks on the default
    freshness), with the same fingerprints. A changed fingerprint is always written.
    Refreshed items are dated ``at``; the confirmation is dated ``confirmed_at`` when
    given (to keep an earlier one's time), else ``at``.
    """

    confirm = getattr(knowledge, "confirm_entry", None)
    if not callable(confirm):
        return None
    basis = _refreshed_basis(validity, verdicts, at)
    if every_use_only and _unchanged(validity, basis, at, rewrite_seconds):
        return None
    try:
        return await confirm(
            validity.entry_id,
            expected_revision=validity.entry_revision,
            confirmed_at=at if confirmed_at is None else confirmed_at,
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


def _refreshed_now(
    verdicts: Iterable[KnowledgeCheckVerdict],
) -> dict[tuple[str, str], str | None]:
    """The fingerprints still-correct ``verdicts`` refreshed, by kind and reference."""

    refreshed: dict[tuple[str, str], str | None] = {}
    for verdict in verdicts:
        if verdict.outcome != "still_correct":
            continue
        for refresh in verdict.refreshed:
            refreshed[(refresh.kind, refresh.reference)] = refresh.fingerprint
    return refreshed


def _changed_kinds(
    validity: KnowledgeValidity, verdicts: Iterable[KnowledgeCheckVerdict]
) -> frozenset[str]:
    """The kinds of the items whose fingerprint the still-correct ``verdicts`` just found
    changed from the one stored."""

    stored = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
    return frozenset(
        key[0]
        for key, fingerprint in _refreshed_now(verdicts).items()
        if key in stored and stored[key] != fingerprint
    )


def _watching(
    checks: KnowledgeChecks, spared: Iterable[KnowledgeCheck], changed: frozenset[str]
) -> list[KnowledgeCheck]:
    """The checks spared by their freshness (a window, the plain floor, the session's
    memory) that watch a kind that just changed: a change runs every check that watches
    it, so a window means at most that long. One with no ``basis_kinds`` watches nothing
    and keeps its pure time window."""

    return [
        check for check in spared if check.basis_kinds is not None and check.basis_kinds & changed
    ]


def _judged_verdicts(
    verdicts: Sequence[KnowledgeCheckVerdict], unjudged: Sequence[KnowledgeCheck]
) -> list[KnowledgeCheckVerdict]:
    """``verdicts`` without the refreshed fingerprints of items a check in ``unjudged``
    watches (its ``basis_kinds``; every kind for an ``UNTIL_CHANGED`` check with none,
    and none for any other check with none).

    The one rule for moving a stored fingerprint: it moves only once every applicable
    check that watches it judged the change in this record, whatever its freshness, by
    running and finding it still correct, by standing on it unchanged, or through a
    person's "still correct". One that was held, spared, got no slot or is still running
    hasn't, so the fingerprint stays as it was, and the change stays visible until it has
    judged it: a stored fingerprint is never a change some watching check didn't see."""

    if not unjudged:
        return list(verdicts)
    if any(check.basis_kinds is None for check in unjudged):
        kept: frozenset[str] | None = None
    else:
        kept = frozenset(kind for check in unjudged for kind in (check.basis_kinds or frozenset()))
    filtered: list[KnowledgeCheckVerdict] = []
    for verdict in verdicts:
        if verdict.outcome != "still_correct" or not verdict.refreshed:
            filtered.append(verdict)
            continue
        refreshed = [
            refresh
            for refresh in verdict.refreshed
            if kept is not None and refresh.kind not in kept
        ]
        filtered.append(KnowledgeCheckVerdict.still_correct(refreshed))
    return filtered


def _owe_watchers(
    checks: KnowledgeChecks,
    knowledge: Any,
    validity: KnowledgeValidity,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    applicable: Iterable[KnowledgeCheck],
    judged: Collection[str],
    flagged: Collection[str] = (),
) -> bool:
    """The other half of the invariant (``_judged_verdicts``): a withheld change is always
    visible and always due. A check that watches a kind ``ran`` just found changed, but
    didn't judge the change (spared, cut short by the deadline, can't tell, or never
    started), is owed it: due on the next use or pass, whatever its window or floor, until
    it judges it; and the caller doesn't show the revision as checked meanwhile (returns
    ``True``). Kept by the store and scope read through, so it outlives the session.
    A recheck isn't owed: the change stays stored as unjudged, so it sees it again, within
    its own floor. Nor is a check whose flag shows: one that found the revision wrong now,
    or one with an open flag of its own on it (``flagged``, a kept wrong verdict included
    with no notice store), which is never rerun for a change; such a check drops out of
    what is owed."""

    changed = _changed_kinds(validity, [verdict for _, verdict in ran])
    verdicts = {check.id: verdict for check, verdict in ran}
    owed = [
        check.id
        for check in _watching(checks, applicable, changed)
        if check.id not in judged
        and check.id not in flagged
        and checks._fresh_for(check) != UNTIL_CHANGED
        and getattr(verdicts.get(check.id), "outcome", None) != "wrong"
    ]
    ref = KnowledgeRevisionRef(entry_id=validity.entry_id, revision=validity.entry_revision)
    checks._owe(_here(_reader_identity(knowledge)), ref, owed, settled=[*verdicts, *flagged])
    return bool(owed)


async def _wake_watchers(
    checks: KnowledgeChecks,
    spared: Sequence[KnowledgeCheck],
    validity: KnowledgeValidity,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    run: Callable[[list[KnowledgeCheck]], Awaitable[None]],
) -> None:
    """Run each of ``spared`` that watches a kind the verdicts in ``ran`` found changed,
    then those the new verdicts wake, until nothing new wakes: a change runs every check
    that watches it, whichever batch found it. ``run`` runs a batch and adds its verdicts
    to ``ran``, within the caller's deadline; a woken check it couldn't run is owed the
    change (_owe_watchers)."""

    woken: set[str] = set()
    while True:
        done = {check.id for check, _ in ran} | woken
        batch = [
            check
            for check in _watching(checks, spared, _changed_kinds(validity, [v for _, v in ran]))
            if check.id not in done
        ]
        if not batch:
            return
        woken.update(check.id for check in batch)
        await run(batch)


def _plain_floor_earned(
    checks: KnowledgeChecks,
    applicable: Iterable[KnowledgeCheck],
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    validity: KnowledgeValidity,
    judged: Collection[str],
    flagged: Collection[str] = (),
) -> bool:
    """Whether the plain floor may count from now for a revision: every applicable plain
    check on the default freshness judged it in this record (``judged``: ran and found it
    still correct, or carries a person's "still correct") or is spared by its own open
    flag (``flagged``), at least one of them ran, and what they found changed nothing.
    The floor spares all of them, so it is never earned by some while others never ran."""

    plain = [verdict for check, verdict in ran if checks._plain_default(check)]
    return (
        bool(plain)
        and all(
            check.id in judged or check.id in flagged
            for check in applicable
            if checks._plain_default(check)
        )
        and _basis_seen(validity, plain) == _basis_seen(validity)
    )


def _merged_record(record: KnowledgeValidity, other: KnowledgeValidity) -> KnowledgeValidity:
    """``record`` with ``other``'s writes applied as a store applies a confirmation and
    renewals: each check's later renewal, each basis item's later observation
    (``_newer_items``), and the later confirmation time with who made it. A store keeps
    a confirmation's time when it only moves fingerprints, so the times tie and the
    items decide; an item's latest fingerprint is one the record that observed it last
    judged."""

    renewed = dict(record.renewed)
    for check_id, at in other.renewed.items():
        renewed[check_id] = max(at, renewed.get(check_id, at))
    newer = _newer_items(record.basis, list(other.basis))
    update: dict[str, Any] = {
        "renewed": renewed,
        "basis": refreshed_knowledge_basis(record.basis, newer),
    }
    later = other.last_confirmed_at
    if later is not None and (record.last_confirmed_at is None or later > record.last_confirmed_at):
        update.update(last_confirmed_at=later, last_confirmed_by=other.last_confirmed_by)
    return record.model_copy(update=update)


class _Shadow:
    """A record of one revision that is never stored: what ``_record_judgements`` writes
    to it is applied by the same rules, and refused for the same reader and binding,
    as a store applies (``_knowledge_confirmation``, ``_knowledge_check_renewals``,
    ``runtime_knowledge_operation``), starting from ``validity``; ``scope`` is the
    reader's (None refuses, as a store without one does)."""

    def __init__(
        self,
        entry: KnowledgeEntry,
        validity: KnowledgeValidity,
        scope: KnowledgeAccessScope | None,
    ) -> None:
        self.entry = entry
        self.scope = scope
        self.written = False
        self.renewed = dict(validity.renewed)
        self.confirmation = (
            None
            if validity.last_confirmed_at is None
            else KnowledgeConfirmation(
                entry_id=entry.id,
                entry_revision=entry.revision,
                confirmed_at=validity.last_confirmed_at,
                basis=validity.basis,
                confirmed_by=validity.last_confirmed_by,
            )
        )

    def _operation_scope(self) -> KnowledgeAccessScope:
        if self.scope is None:
            raise KnowledgeAccessDenied("confirm_entry")
        return intersect_scope(self.scope)

    @runtime_knowledge_operation("modify")
    async def confirm_entry(
        self,
        entry_id: str,
        *,
        expected_revision: int,
        confirmed_at: datetime,
        basis: Sequence[KnowledgeBasisItem] | None = None,
        confirmed_by: KnowledgeConfirmer | None = None,
    ) -> KnowledgeConfirmation:
        _, at, refreshed = _confirmation_arguments(
            entry_id,
            expected_revision=expected_revision,
            confirmed_at=confirmed_at,
            basis=basis,
            confirmed_by=confirmed_by,
        )
        self.confirmation = _knowledge_confirmation(
            self._operation_scope(),
            entry_id,
            self.entry,
            expected_revision=expected_revision,
            confirmed_at=at or confirmed_at,
            basis=refreshed,
            previous=self.confirmation,
            confirmed_by=confirmed_by,
        )
        self.written = True
        return self.confirmation

    @runtime_knowledge_operation("modify")
    async def record_check_renewals(
        self, entry_id: str, *, expected_revision: int, renewed: Mapping[str, datetime]
    ) -> dict[str, datetime]:
        self.renewed = _knowledge_check_renewals(
            self._operation_scope(),
            entry_id,
            self.entry,
            expected_revision=expected_revision,
            renewed=renewed,
            previous=self.renewed,
        )
        self.written = True
        return dict(self.renewed)


async def _record_use(
    checks: KnowledgeChecks,
    knowledge: Any,
    entry: KnowledgeEntry,
    validity: KnowledgeValidity,
    view: KnowledgeValidity,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    at: datetime,
    *,
    applicable: Sequence[KnowledgeCheck],
    judged: Collection[str],
    acknowledged: Collection[str] = (),
) -> None:
    """Record what a use at use found, through ``_record_judgements``. Under a member
    binding an agent's recheck read only what that member may read, so the store gets
    the record as if no agent recheck had judged the revision; the binding keeps, in
    process, the whole record written onto what it decided with (``view``) in a
    ``_Shadow``, which its later uses decide with (``KnowledgeChecks._shadowed``).
    What the store gets depends on the binding alone: a reader that can't be told apart
    (``_reader_identity``) keeps no shadow, but its agent rechecks are left out all the
    same."""

    from cayu.resource_access import current_binding

    here = _here(_reader_identity(knowledge))
    bound = current_binding() is not None
    agents = {check.id for check in applicable if bound and _is_agent_recheck(check)}
    shared = [(check, verdict) for check, verdict in ran if check.id not in agents]
    if shared:
        await _record_judgements(
            checks,
            knowledge,
            validity,
            shared,
            at,
            applicable=applicable,
            unjudged=[
                check for check in applicable if check.id in agents or check.id not in judged
            ],
            acknowledged=acknowledged,
        )
    if not bound or here is None or len(here) == 2:
        return
    bound_scope = getattr(knowledge, "bound_access_scope", None)
    shadow = _Shadow(entry, view, bound_scope() if callable(bound_scope) else None)
    for write in ("confirm_entry", "record_check_renewals"):
        if not callable(getattr(knowledge, write, None)):
            # What the store can't record, the shadow doesn't either.
            setattr(shadow, write, None)
    await _record_judgements(
        checks,
        shadow,
        view,
        ran,
        at,
        applicable=applicable,
        unjudged=[check for check in applicable if check.id not in judged],
        acknowledged=acknowledged,
    )
    if shadow.written:
        ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
        checks._keep_shadow(
            here,
            ref,
            current_knowledge_validity(entry, shadow.confirmation, shadow.renewed),
            at,
            any(
                check.id in agents
                and (verdict.outcome == "still_correct" or check.id in acknowledged)
                for check, verdict in ran
            ),
        )


async def _record_judgements(
    checks: KnowledgeChecks,
    knowledge: Any,
    validity: KnowledgeValidity,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    at: datetime,
    *,
    applicable: Sequence[KnowledgeCheck],
    unjudged: Sequence[KnowledgeCheck] = (),
    acknowledged: Collection[str] = (),
) -> KnowledgeConfirmation | None:
    """Record what the checks that ran found, for a caller that found nothing wrong and
    nothing it couldn't tell. The one place the rules live, so the waited use, the run
    left in the background and the scheduled pass can't record differently:

    - A new confirmation, at ``at``, only when every one of ``applicable`` ran and found
      the revision still correct in this record, or carries a person's "still correct"
      for its reason (``acknowledged``, by check id), which counts as the check saying
      so. A check that stood on unchanged fingerprints, was spared by a window or a
      floor, or didn't run for any other reason never makes one: it keeps its own time.
    - Otherwise each check records only what it did itself: one that ran and found it
      still correct records its own renewal (``renewed``), and the confirmation keeps
      its own time and confirmer.
    - A stored fingerprint moves only once every applicable check that watches it judged
      the change, whatever its freshness; ``unjudged`` are those that haven't
      (``_judged_verdicts``).
    - A plain check whose observed fingerprint is withheld that way isn't renewed: its
      floor would hide the change it has to keep reporting until the recheck judged it.
    - A renewal with nothing changed is left out while each check's is recent
      (``_renewal_current``).
    - Renewals are kept apart from confirmations (``record_check_renewals``): with no
      confirmation yet none is made, so ``last_confirmed_at`` and what the model is told
      come only from a real one, and a recheck with no renewal of its own and no real
      confirmation counts as never run."""

    raw = [verdict for _, verdict in ran]
    # A check with no basis kinds watches every kind if it is a recheck, and none if not.
    verdicts = _judged_verdicts(
        raw,
        [
            check
            for check in unjudged
            if check.basis_kinds is not None or checks._fresh_for(check) == UNTIL_CHANGED
        ],
    )
    passed = {check.id for check, verdict in ran if verdict.outcome == "still_correct"}
    if not unjudged and passed | set(acknowledged) >= {check.id for check in applicable}:
        plain = all(checks._plain_default(check) for check, _ in ran)
        every_use_only = all(checks._fresh_for(check) == EVERY_USE for check in applicable)
        return await _confirm(
            knowledge,
            validity,
            verdicts,
            at,
            every_use_only=every_use_only,
            rewrite_seconds=_PLAIN_REWRITE_SECONDS if plain else CONFIRMATION_REWRITE_SECONDS,
            confirmed_by=_checks_confirmer(ran),
        )
    stored = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
    renewing: list[KnowledgeCheck] = []
    for (check, verdict), judged in zip(ran, verdicts, strict=True):
        if verdict.outcome != "still_correct" and check.id not in acknowledged:
            continue
        if checks._fresh_for(check) != UNTIL_CHANGED:
            kept = {(refresh.kind, refresh.reference) for refresh in judged.refreshed}
            if any(
                (refresh.kind, refresh.reference) in stored
                and (refresh.kind, refresh.reference) not in kept
                and refresh.fingerprint != stored[(refresh.kind, refresh.reference)]
                for refresh in verdict.refreshed
            ):
                # It saw a change a recheck hasn't judged: no floor, keep reporting it.
                continue
        renewing.append(check)
    if not renewing:
        return None
    changed = _basis_seen(validity, verdicts) != _basis_seen(validity)
    if not changed and all(checks._renewal_current(check, validity, at) for check in renewing):
        return None
    confirmation = None
    if changed and validity.last_confirmed_at is not None:
        # The fingerprints every watching recheck judged move on the real confirmation,
        # which keeps its own time and confirmer. With none yet, they wait for one.
        confirmation = await _confirm(
            knowledge,
            validity,
            verdicts,
            at,
            confirmed_by=validity.last_confirmed_by,
            confirmed_at=validity.last_confirmed_at,
        )
    await _renew(knowledge, validity, {check.id: at for check in renewing})
    return confirmation


async def _renew(
    knowledge: Any, validity: KnowledgeValidity, renewed: Mapping[str, datetime]
) -> None:
    """Record the checks' own renewals (``read_check_renewals``), apart from any
    confirmation: a renewal never sets or moves a confirmation's time."""

    record = getattr(knowledge, "record_check_renewals", None)
    if not callable(record):
        return
    try:
        await record(
            validity.entry_id, expected_revision=validity.entry_revision, renewed=dict(renewed)
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        _LOG.info(
            "Knowledge checks renewed themselves on %s@%d but couldn't record it: %s",
            validity.entry_id,
            validity.entry_revision,
            type(error).__name__,
        )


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
    validity: KnowledgeValidity,
    basis: list[KnowledgeBasisItem] | None,
    at: datetime,
    rewrite_seconds: float = CONFIRMATION_REWRITE_SECONDS,
) -> bool:
    last = validity.last_confirmed_at
    if last is None or at - min(last, at) >= timedelta(seconds=rewrite_seconds):
        return False
    stored = {(item.kind, item.reference): item.fingerprint for item in validity.basis}
    return all(stored.get((item.kind, item.reference)) == item.fingerprint for item in basis or ())


def _unrecorded_flag(
    finding: KnowledgeFlagFinding, at: datetime, store_id: str | None
) -> KnowledgeFlag:
    """The flag a wrong verdict shows when there is no notice store to keep it in."""

    notice = Notice(
        key=knowledge_flag_key(finding.ref, finding.reason, store_id),
        occurrence=1,
        status="open",
        severity=finding.severity,
        title=finding.title,
        text=finding.flag_text,
        raised_at=at,
        updated_at=at,
        text_audience=bound_text_audience(finding.audience, finding.flag_text),
    )
    return UnrecordedKnowledgeFlag(
        ref=finding.ref, reason=finding.reason, notice=notice, store_id=store_id
    )


async def _raise(
    binding: KnowledgeCheckBinding,
    finding: KnowledgeFlagFinding,
    at: datetime,
    knowledge: Any = None,
    *,
    store: object,
) -> KnowledgeFlag:
    """Raise ``finding``'s flag on the revision in the store ``store`` reads (a knowledge
    store, or a reader that says what it wraps). Given a result's ``_LimitedReader``, the
    raise takes turns with that result's other raises, so a result with many wrong
    verdicts makes no more notice writes at once than its ``max_concurrency``. The
    verdict is never lost: when the store's identity or the write fails, the flag is
    returned unrecorded, and the use still shows it."""

    writer = binding.writer if binding.writer is not None else binding.notices
    if writer is None:
        # Shown only in this session: no identity is needed to keep it apart.
        return _unrecorded_flag(finding, at, None)
    turn: contextlib.AbstractAsyncContextManager[Any] = (
        knowledge.turn() if isinstance(knowledge, _LimitedReader) else contextlib.nullcontext()
    )
    store_id: str | None = None
    try:
        # Strict: an identity the store can't give now must not raise a flag naming none,
        # which every store would see.
        store_id = await knowledge_reader_store_id(store, strict=True)
        async with turn:
            return await raise_knowledge_flag(
                writer,
                finding.ref,
                finding.reason,
                finding.title,
                text=finding.flag_text,
                severity=finding.severity,
                reopen_if_changed=True,
                audience=finding.audience,
                store_id=store_id,
                reader=binding.notices,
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
        return _unrecorded_flag(finding, at, store_id)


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
    if correction.text == entry.text and correction.title in (None, entry.title):
        # It says what the revision already says: there is nothing to write.
        return False
    support = await check_correction_support(
        knowledge, entry, correction, check_id=check.id, evidence=verdict.evidence
    )
    if support is None:
        return False
    found: dict[str, Any] = {
        "reason": verdict.reason,
        "check_id": check.id,
        "evidence": verdict.evidence,
        "at": at,
        "support": support,
    }
    route, activation = await _correction_route(
        checks, knowledge, entry, check, verdict, at, support
    )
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
        # It carries its own run's audience (knowledge_correction_audience).
        await propose_knowledge_correction(
            knowledge, entry, correction, audience=verdict.audience, **found
        )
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
    support: ChangeEvidence,
) -> tuple[Literal["correct", "propose", "none"], dict[str, Any] | None]:
    """Whether to publish the verdict's correction, propose it, or write nothing, and
    what the application's rule decided when it was asked."""

    correction = verdict.correction
    assert correction is not None and verdict.reason is not None
    assert verdict.evidence is not None
    reviewed = check.review_corrections or (
        checks.wrong == "propose"
        and (
            checks.governance is None or checks.governance.mode is KnowledgeGovernanceMode.REVIEWED
        )
    )
    if reviewed or repeats_own_correction(entry, check.id, correction):
        return "propose", None
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    proposed = await knowledge_correction_proposed(knowledge, entry, verdict.reason)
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
        support=support,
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


def _redacted_for_writer(writer: object, text: str | None) -> str | None:
    """Apply ``writer.redact_json`` to ``text`` when ``writer`` provides it (``CayuApp``)."""

    if type(text) is not str:
        return text
    redact = getattr(writer, "redact_json", None)
    if not callable(redact):
        return text
    redacted = redact(text)
    return redacted if type(redacted) is str else text


def _accepted_flag(
    flagged: Mapping[str, KnowledgeFlag],
    finding: KnowledgeFlagFinding,
    writer: object,
) -> KnowledgeFlag | None:
    """The pre-run acknowledged flag ``finding`` repeats, or ``None``."""

    accepted = flagged.get(finding.reason)
    if accepted is None or accepted.status != "acknowledged":
        return None
    stored_text = _redacted_for_writer(writer, finding.flag_text)
    if not _same_stored_text(accepted.notice, stored_text):
        return None
    return accepted


async def _verify_accepted_flag(
    accepted: KnowledgeFlag,
    reader_store: NoticeStore | None,
) -> tuple[Literal["still_accepted", "reopened", "superseded", "unknown"], KnowledgeFlag | None]:
    """Verify ``accepted`` still stands in ``reader_store`` before counting a stale repeat
    of it as a pass."""

    if reader_store is None:
        return "unknown", None
    try:
        live = await reader_store.get_notice(accepted.notice.key)
    except asyncio.CancelledError:
        raise
    except Exception:
        return "unknown", None
    if live is None:
        return "superseded", None
    if (
        live.status == "acknowledged"
        and live.occurrence == accepted.notice.occurrence
        and live.text == accepted.notice.text
    ):
        return "still_accepted", accepted
    live_flag = KnowledgeFlag(
        ref=accepted.ref, reason=accepted.reason, notice=live, store_id=accepted.store_id
    )
    if live.status == "open":
        return "reopened", live_flag
    return "superseded", live_flag


async def _record(
    notices: NoticeWriter,
    finding: KnowledgeFlagFinding,
    store_id: str | None,
    *,
    reader: NoticeStore | None = None,
) -> None:
    """Raise ``finding``'s flag; one that can't be raised is logged, and nothing more."""

    try:
        await raise_knowledge_flag(
            notices,
            finding.ref,
            finding.reason,
            finding.title,
            text=finding.flag_text,
            severity=finding.severity,
            reopen_if_changed=True,
            audience=finding.audience,
            store_id=store_id,
            reader=reader,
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


@dataclass(frozen=True)
class _SeenFlag:
    """One flag as the last successful read that covers it left it."""

    flag: KnowledgeFlag
    open: bool
    #: Open at some time in this use: its own check then didn't judge the revision again.
    was_open: bool
    #: A question to a person (``ask_on_cannot_tell``) that this use raised.
    asked_now: bool


@dataclass
class KnowledgeAtUseVerdicts:
    """All that one use knows about the revisions about to be shown.

    Every read and check of the use only adds to it: a later answer replaces an earlier one,
    and a read that fails replaces nothing, so a flag known to be open stays open until a
    later read says it isn't. These are facts, never what is shown, which
    ``cayu.knowledge.at_use`` decides from them once the checks are done.

    ``unchecked`` are the revisions no check judged just now, one that a check's correction
    replaced among them.
    """

    seen: dict[KnowledgeRevisionRef, dict[str, _SeenFlag]] = field(default_factory=dict)
    unchecked: set[KnowledgeRevisionRef] = field(default_factory=set)
    #: Revisions shown while a check of them runs on in the background.
    rechecking: set[KnowledgeRevisionRef] = field(default_factory=set)
    #: The current entries, by ID; ``None`` for one the reader can't see.
    entries: dict[str, KnowledgeEntry | None] = field(default_factory=dict)
    #: The revisions the use waited on something outside for: a check that reads more than
    #: the entry ran, or its time ran out.
    waited: set[KnowledgeRevisionRef] = field(default_factory=set)
    #: What reads the flags in the checks' store; ``None`` without one, and until the
    #: store's identity was read.
    store_flags: StoreFlags | None = None
    #: Whether the last read of all the flags failed.
    flags_unread: bool = False

    def saw(self, flag: KnowledgeFlag, *, asked_now: bool = False) -> None:
        """Add ``flag`` as a read or a raise just gave it."""

        listed = self.seen.setdefault(flag.ref, {})
        before = listed.pop(flag.notice.key, None)
        is_open = flag.status == "open"
        listed[flag.notice.key] = _SeenFlag(
            flag,
            open=is_open,
            was_open=is_open or (before is not None and before.was_open),
            asked_now=asked_now or (before is not None and before.asked_now),
        )

    @contextlib.asynccontextmanager
    async def reading(self, entry_ids: Iterable[str]) -> AsyncIterator[dict[str, KnowledgeEntry]]:
        """Add what the block finds of ``entry_ids`` as they are now, unless it raises; one
        it doesn't find is one the reader can't see. An entry that something else added
        meanwhile, a correction published during the read say, stays."""

        before = {entry_id: self.entries.get(entry_id) for entry_id in entry_ids}
        found: dict[str, KnowledgeEntry] = {}
        yield found
        for entry_id, known in before.items():
            if self.entries.get(entry_id) is known:
                self.entries[entry_id] = found.get(entry_id)

    async def read_flags(
        self, notices: NoticeStore, knowledge: Any, refs: list[KnowledgeRevisionRef]
    ) -> None:
        """Read every open and acknowledged flag on ``refs`` that is ``knowledge``'s store's.
        One seen before and not found now is closed, but for a flag no store holds."""

        self.flags_unread = True
        if self.store_flags is None:
            # This store's flags and unnamed ones, not another store's on the same ids. An
            # identity the store can't give now is a failed read, not a store with none:
            # that would hide its own flags and still say they were read.
            self.store_flags = await StoreFlags.of(notices, knowledge)
        before = [(ref, key, seen) for ref, of in self.seen.items() for key, seen in of.items()]
        found = await self.store_flags.current(refs, statuses=("open", "acknowledged"))
        self.flags_unread = False
        for ref, key, seen in before:
            # Not one raised while this read ran, by a check past its deadline say.
            if self.seen[ref].get(key) is seen and not isinstance(
                seen.flag, UnrecordedKnowledgeFlag
            ):
                self.seen[ref][key] = replace(seen, open=False)
        for flags in found.values():
            for flag in flags:
                self.saw(flag)

    def open_flags(self, ref: KnowledgeRevisionRef) -> list[KnowledgeFlag]:
        """The flags on ``ref`` known to be open; one that no store holds only when a store
        holds none for its reason."""

        known = [seen.flag for seen in self.seen.get(ref, {}).values() if seen.open]
        held = {f.reason for f in known if not isinstance(f, UnrecordedKnowledgeFlag)}
        return [
            flag
            for flag in known
            if not isinstance(flag, UnrecordedKnowledgeFlag) or flag.reason not in held
        ]

    @property
    def flags(self) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]]:
        """Every flag known to be open, by revision."""

        return {ref: flags for ref in self.seen if (flags := self.open_flags(ref))}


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
    read = getattr(knowledge, "read_check_renewals", None)
    renewed: Any = {}
    if callable(read):
        try:
            renewed = await read(entry.id, revision=entry.revision)
        except asyncio.CancelledError:
            raise
        except Exception:
            renewed = {}
    try:
        return current_knowledge_validity(
            entry, confirmation, renewed if isinstance(renewed, Mapping) else None
        )
    except ValueError:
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
    recorder: Any = None,
    facts: KnowledgeAtUseVerdicts | None = None,
) -> tuple[list[KnowledgeFlag], bool]:
    """The open flags to show for ``ref`` and whether it counts as not checked.

    Both say what is known of exactly ``ref``, not what is shown for it: whoever shows it
    reads the entry and its flags once every check is done.

    The checks that proceed (``while_rechecking="proceed"``) are left running in the
    background, which records their verdicts through ``recorder`` (the caller's store,
    ``knowledge`` when ``None``); ``ref`` is then added to ``facts.rechecking``. What else
    is learned on the way (the entry read, a question asked, a wait) goes into ``facts``.

    ``existing`` is the open and acknowledged flags already raised, or ``None`` when there
    is no notice store or it couldn't be read.

    One decision covers the revision. The checks that apply to it are worked out first; it
    is fresh while a confirmation is younger than the shortest window among those with a
    window. A fresh revision runs only its ``EVERY_USE`` checks. Otherwise every applicable
    check with a window or ``EVERY_USE`` runs, except one whose own flag is on the revision
    or whose verdict this session is younger than that window. ``UNTIL_CHANGED`` checks are
    decided after those have run (:meth:`KnowledgeChecks._until_changed_standing`): one runs
    when nothing confirmed the revision, when the checks that just ran saw something it
    rests on change (or couldn't tell, or found it wrong), or, when nothing watches its
    fingerprints, on its first use in this session. A confirmation is recorded only when
    the revision wasn't fresh and every applicable check ran now and found it still
    correct, has a person's "still correct" (an acknowledged flag) for its reason, or is an
    ``UNTIL_CHANGED`` check whose "still correct" stands because nothing changed, and no
    check said wrong or couldn't tell.
    """

    checks = binding.checks
    facts = KnowledgeAtUseVerdicts() if facts is None else facts
    # Read under the caller's scope: a revision it can't read is neither checked nor told.
    try:
        entry = await knowledge.get_entry(ref.entry_id)
    except (KnowledgeAccessDenied, ResourceAccessDenied, KeyError):
        entry = None
    if not isinstance(entry, KnowledgeEntry) or entry.id != ref.entry_id:
        facts.entries[ref.entry_id] = None
        return [], False
    if entry.revision != ref.revision:
        applied = knowledge_correction_applied(entry)
        if (
            entry.status is KnowledgeStatus.ACTIVE
            and applied is not None
            and applied.corrected == ref
        ):
            # A check's correction replaced it. Nothing judges it; the correction's text is
            # shown in its place if it still stands by then.
            return [], True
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
    # Under a member binding every decision below reads its shadow of the record; what
    # is written to the store is still decided on ``validity`` (_record_use).
    here = _here(_reader_identity(knowledge))
    shadow_view = checks._shadowed(here, ref, validity, now)
    windowed = checks._windowed(applicable)
    window = checks._window([*applicable, *failed])
    flagged = {flag.reason: flag for flag in (existing or {}).get(ref, ())}
    # A check whose flags on the revision are all acknowledged counts its latest
    # acknowledgement time as when it last found the revision correct.
    view = _with_acknowledged_renewals(shadow_view, applicable, flagged)
    # Fresh while every check with a window was renewed within the shortest window. One
    # with an open flag of its own isn't rerun for it, so it never renews and never holds
    # the window open.
    renewing = [check for check in windowed if not _has_open_flag(check, flagged)]
    fresh = (
        not failed
        and bool(renewing)
        and checks._within(checks._windowed_renewed_at(renewing, view), window, now)
    )
    until_changed = checks._until_changed(applicable)
    plain_renewed = checks._plain_renewed_at(applicable, view)
    # Renewed (or watched in this process) within the plain floor: plain checks that set
    # no freshness, and rechecks, don't run.
    recent = not failed and checks._recently_watched(
        here, ref, plain_renewed, checks.plain_floor, now
    )
    # Renewed within the grace: such a plain check that couldn't run (no slot, out of
    # time) doesn't mark the revision "Not checked".
    graced = not failed and checks._within(plain_renewed, _NOT_RUN_GRACE, now)
    shown: list[KnowledgeFlag] = []
    # The checks whose flag on the revision is in force (open, kept, remembered or found
    # now): any blocks a confirmation. One whose run now finds the revision still correct
    # drops out, so a superseded kept verdict never blocks one.
    blockers: set[str] = set()
    # A revision some check couldn't judge counts as not checked even when another found
    # it wrong: with flags hidden, nothing else would keep it from looking checked.
    unsure = bool(failed)
    # Something new about the source: a check found it wrong, or ran and couldn't tell.
    news = bool(failed)
    # A plain check that didn't run within the grace: not marked, but not confirmed.
    incomplete = False
    ran: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    proceeding: list[KnowledgeCheck] = []
    later: list[KnowledgeCheck] = []
    seen: _BasisSeen | None = None
    kept_flags: dict[str, _Remembered] = {}
    # The rechecks that judged the revision in this use: ran and found it still correct,
    # stood on it unchanged, or carry a person's "still correct". Only those let a stored
    # fingerprint they watch move (_judged_verdicts).
    judged_ids: set[str] = set()
    # Checks with a person's "still correct" (an acknowledged flag of their own).
    acked_ids: set[str] = set()
    # Checks with an open flag of their own, shown and not rerun.
    own_open: set[str] = set()
    # Checks spared by this session's still-correct verdict.
    remembered_correct: set[str] = set()
    # Checks whose kept wrong verdict has expired: due now, whatever else would spare them,
    # with that verdict's flag shown until their run returns a verdict.
    due: dict[str, KnowledgeFlag] = {}
    # Those of them whose wrong verdict (found now, kept, or this session's) is in force:
    # the plain floor is never recorded then. Another check's open flag doesn't stop it.
    wrong_by: set[str] = set()

    def keep_shown(check: KnowledgeCheck) -> bool:
        """Show the wrong verdict kept for ``check`` with no notice store to keep its flag
        (it shows on every use until a check finds the revision still correct or the
        revision moves on); whether that verdict also spares the check: for an hour on the
        default freshness (as an open flag of its own would, but nothing settles this
        one), and within its window as a remembered verdict does. An explicit
        ``EVERY_USE`` check reruns. A recheck is never spared by a flag here, only by
        ``recheck_floor`` from when it found the revision wrong; past it, a change runs it.

        On the default freshness and for a recheck, a kept verdict an hour old makes its
        own check due (``due``). Its flag is still shown until that run returns a verdict
        (a rerun left running in the background shows it meanwhile, as before), but it no
        longer counts as a flag on the revision: it neither blocks a confirmation nor
        spares a recheck as already shown."""

        kept = (
            checks._kept_wrong(_run_key(check, ref, knowledge)) if binding.notices is None else None
        )
        if kept is None or kept.flag is None:
            return False
        default = checks._plain_default(check) or check in until_changed
        if default and not checks._within(kept.at, _KEPT_WRONG_FOR, now):
            kept_flags[check.id] = kept
            due[check.id] = kept.flag
            shown.append(kept.flag)
            return False
        kept_flags[check.id] = kept
        blockers.add(check.id)
        wrong_by.add(check.id)
        shown.append(kept.flag)
        if check in until_changed:
            return checks._within(kept.at, checks.recheck_floor, now)
        return default or (check in windowed and checks._within(kept.at, window, now))

    def own_flag(check: KnowledgeCheck) -> bool:
        """Whether an open flag of ``check``'s own is on the revision. An open flag is
        already shown by the flag lookup, so the check isn't rerun; one whose flags on the
        revision are all acknowledged runs by its ordinary freshness instead."""

        if not _has_open_flag(check, flagged):
            return False
        blockers.add(check.id)
        own_open.add(check.id)
        return True

    def remembered(check: KnowledgeCheck, basis: _BasisSeen | None = None) -> bool:
        """Whether this session's verdict stands for ``check``; a wrong one is shown."""

        found = checks._remembered(session_id, check, ref, window, now, basis, reader=knowledge)
        if found is not None and found.flag is not None and existing is not None:
            # This session found it wrong, and the flag it raised has since been
            # acknowledged or resolved: don't treat the old open flag as standing.
            found = None
        if found is None:
            return False
        if found.flag is not None:
            blockers.add(check.id)
            wrong_by.add(check.id)
            if found.flag.status == "open" and check.id not in kept_flags:
                shown.append(found.flag)
        else:
            remembered_correct.add(check.id)
        return True

    def flag_held(check: KnowledgeCheck) -> bool:
        """The one gate before any run list (first, spared and so woken, owed, the
        recheck group): whether an open flag of ``check``'s own keeps it from running now.
        An open one in the notice store, or with none a wrong verdict kept within its spare
        (:func:`keep_shown`), is shown and blocks a confirmation. Called once per check,
        before any freshness shortcut."""

        return keep_shown(check) or own_flag(check)

    async def run(to_run: list[KnowledgeCheck], basis: _BasisSeen | None = None) -> None:
        """Run ``to_run``: the ones that proceed are left to the background, the others
        waited for. On a revision a recheck applies to, the plain checks are its evidence,
        so they are waited for even when they would proceed. The rechecks (``basis``
        given) are one group, left to the background only when every one proceeds."""

        nonlocal unsure, news, incomplete
        # An agent's recheck held by its last run that couldn't tell isn't started, owed or
        # due included: not checked, as when the floor holds a change (_recheck_held).
        held = [check for check in to_run if checks._recheck_held(check, ref, knowledge, now)]
        if held:
            unsure = True
            to_run = [check for check in to_run if check not in held]
        if basis is not None:
            go = list(to_run) if all(checks._proceeds(check) for check in to_run) else []
        else:
            go = [] if until_changed else [check for check in to_run if checks._proceeds(check)]
        proceeding.extend(go)
        waiting = [check for check in to_run if check not in go]
        if not waiting:
            return
        if any(not isinstance(check.run, _DatePassed) for check in waiting):
            facts.waited.add(ref)
        verdicts = await _run_checks(
            checks, waiting, subject, reader=knowledge, deadline=deadline, turns=turns
        )
        for check, verdict in zip(waiting, verdicts, strict=True):
            ran.append((check, verdict))
            kept = kept_flags.get(check.id)
            if kept is not None and verdict.outcome != "cannot_tell" and kept.flag in shown:
                # A check whose kept verdict was shown (one that reruns on every use, or is
                # due again) returned a verdict: that is what the use shows now.
                shown.remove(kept.flag)
            if verdict.outcome == "wrong":
                finding = _finding(check, ref, verdict)
                writer = binding.writer if binding.writer is not None else binding.notices
                accepted = _accepted_flag(flagged, finding, writer)
                if accepted is not None:
                    # Repeats the acknowledged finding read before this check started:
                    # verify it still stands instead of raising over a concurrent reopen.
                    status, live_flag = await _verify_accepted_flag(accepted, binding.notices)
                    if status == "still_accepted":
                        judged_ids.add(check.id)
                        acked_ids.add(check.id)
                        checks._remember(
                            session_id, check, ref, _Remembered(now, basis=basis), reader=knowledge
                        )
                    elif status == "reopened" and live_flag is not None:
                        news = True
                        wrong_by.add(check.id)
                        blockers.add(check.id)
                        facts.saw(live_flag)
                        shown.append(live_flag)
                    else:
                        unsure = True
                    continue
                flag = await _raise(binding, finding, now, knowledge, store=knowledge)
                facts.saw(flag)
                if flag.status == "acknowledged":
                    # The same finding a person already accepted stays quiet and counts as
                    # the check saying "still correct".
                    judged_ids.add(check.id)
                    acked_ids.add(check.id)
                    checks._remember(
                        session_id, check, ref, _Remembered(now, basis=basis), reader=knowledge
                    )
                    if binding.notices is None:
                        checks._keep_wrong(_run_key(check, ref, knowledge), None)
                        blockers.discard(check.id)
                        wrong_by.discard(check.id)
                else:
                    news = True
                    wrong_by.add(check.id)
                    checks._remember(
                        session_id, check, ref, _Remembered(now, flag, basis), reader=knowledge
                    )
                    if binding.notices is None:
                        # No notice store keeps the flag for other sessions: the registry
                        # keeps it, as for a check left running, so every later use shows it.
                        checks._keep_wrong(_run_key(check, ref, knowledge), _Remembered(now, flag))
                    blockers.add(check.id)
                    shown.append(flag)
                    wrong.append((check, verdict))
            elif verdict.outcome == "still_correct":
                judged_ids.add(check.id)
                checks._remember(
                    session_id, check, ref, _Remembered(now, basis=basis), reader=knowledge
                )
                if binding.notices is None:
                    # Found still correct: a wrong verdict kept for it no longer stands,
                    # and no longer blocks anything.
                    checks._keep_wrong(_run_key(check, ref, knowledge), None)
                    blockers.discard(check.id)
                    wrong_by.discard(check.id)
            elif verdict is _NOT_RUN and graced and checks._plain_default(check):
                incomplete = True
            else:
                unsure = True
                # A check that never ran says nothing about the source.
                news = news or verdict is not _NOT_RUN
                if asks(checks, check, verdict):
                    await ask_about_cannot_tell(
                        binding.writer,
                        binding.notices,
                        ref,
                        verdict,
                        knowledge=knowledge,
                        known=None if existing is None else existing.get(ref, ()),
                        saw=facts.saw,
                    )

    # Checks a change withheld earlier waits on: due now, whatever would spare them.
    owed = checks._owed_checks(here, ref)
    first: list[KnowledgeCheck] = []
    # Spared by their freshness (a window, the plain floor, the session's memory): run
    # after all when the checks that ran saw an item they watch change (_watching).
    spared: list[KnowledgeCheck] = []
    for check in applicable:
        # A recheck, kept verdict included, is decided once the plain checks have run.
        if check in until_changed or flag_held(check):
            continue
        if check.id not in due and check.id not in owed:
            # Owed a change, or due again: run, whatever spares it.
            if (fresh and check in windowed) or (recent and checks._plain_default(check)):
                spared.append(check)
                continue
            if remembered(check):
                if check.id in remembered_correct:
                    spared.append(check)
                continue
        first.append(check)
    if first:
        await run(first)
    await _wake_watchers(checks, spared, view, ran, run)
    verdicts = [verdict for _, verdict in ran]
    checks._warn_if_noisy(validity, verdicts, now)
    if until_changed:
        # Decided on what the plain checks just found (see _until_changed_standing).
        seen = _basis_seen(view, verdicts)
        refreshed = _refreshed_now(verdicts)
        news = news or _refresh_conflict(ran) is not None
        # Already shown as out of date by a flag in the notice store: a recheck could
        # neither clear that flag nor confirm the revision. With no notice store nothing
        # settles a flag, so none spares a recheck; a change runs it.
        shown_wrong = bool(blockers) and binding.notices is not None
        for check in until_changed:
            if flag_held(check):
                continue
            if check.id in due:
                # Its kept wrong verdict expired: rechecked now, whatever else would spare it.
                later.append(check)
                continue
            if remembered(check, seen):
                continue
            standing = checks._recheck_standing(
                check,
                view,
                refreshed=refreshed,
                news=news,
                shown_wrong=shown_wrong,
                recent=recent,
                not_run=[plain for plain, verdict in ran if verdict is _NOT_RUN],
                trigger="at_use",
                now=now,
            )
            if standing == "stands":
                judged_ids.add(check.id)
            elif standing == "held":
                # Something it rests on changed, and the last recheck is too recent to
                # run another: shown as not checked rather than trusted silently.
                unsure = True
            elif standing == "run":
                later.append(check)
    if later:
        await run(later, seen)
        await _wake_watchers(checks, spared, view, ran, run)
    if not ran and not proceeding:
        return shown, unsure
    if _disagree(ran, ref):
        unsure = True
    # A check whose own flag shows (open, or kept with no notice store) is never owed.
    showing = own_open | {check_id for check_id in kept_flags if check_id not in due}
    if _owe_watchers(checks, knowledge, view, ran, applicable, judged_ids, showing):
        # A change some watching check hasn't judged: not shown as checked.
        unsure = True
    if (
        here is not None
        # A windowed check spared as fresh, or another check's open flag, doesn't stop
        # it: the floor spares only the default plain checks, and the flag already spares
        # the recheck.
        and _plain_floor_earned(checks, applicable, ran, view, judged_ids, own_open)
        and not wrong_by
        and not unsure
        and not incomplete
        and not proceeding
    ):
        # The plain checks found nothing changed, and nothing in the whole use failed, was
        # held, was found wrong (now, kept or remembered) or is still running: their floor
        # counts from now in this process, also where no confirmation may be written (a
        # recheck remembered in the session never counts toward one, and another check's
        # open flag in the notice store blocks one). Checks left running record it when
        # they settle, and only when they found it still correct.
        checks._watched_now(here, ref, now)
    if any(verdict.correction is not None for _, verdict in wrong):
        # The verdicts and flags are recorded; what becomes of a correction (asking the
        # application's rule, publishing or proposing) runs to its end on its own, so a
        # rule slower than the read waits loses nothing. The read waits for it until its
        # deadline and shows what is there by then.
        settling = _start_settling(_settle_corrections(checks, knowledge, entry, wrong, now))
        loop = asyncio.get_running_loop()
        # Stop a little before the deadline the result waits to, so what was found (the
        # flags) lands in the result rather than racing its cut-off.
        left = deadline - loop.time() - MIN_KNOWLEDGE_CHECK_SECONDS
        await asyncio.wait({settling}, timeout=max(0.0, left))
    # Confirmed when every applicable check ran now and found it still correct (or has a
    # person's "still correct" for its reason, or stands because nothing changed),
    # EVERY_USE checks included: they are never skipped, but what they find is recorded.
    # A verdict remembered from earlier in the session never counts, and a fresh revision
    # isn't confirmed again, so its window isn't reset. Checks left running count as
    # running now: the background run confirms only if they too find it still correct.
    # What the checks found is recorded, when nothing in the use found the revision
    # wrong or couldn't tell; _record_judgements alone decides what: a new confirmation,
    # or each check's own renewal.
    judged = not blockers and not unsure and not incomplete
    if proceeding:
        started = _recheck_in_background(
            binding,
            proceeding,
            subject,
            knowledge=knowledge if recorder is None else recorder,
            session_id=session_id,
            ran=ran,
            # A flag in force blocks the record, unless it is the kept verdict of a check
            # left running that finds the revision still correct (it then no longer is).
            record=not unsure and not incomplete,
            blocked_by=frozenset(blockers),
            applicable=applicable,
            basis=seen,
            judged_ids=frozenset(judged_ids),
            acknowledged=frozenset(acked_ids),
            flagged=frozenset(showing),
            known_flags=dict(flagged),
            view=shadow_view,
        )
        if started:
            facts.rechecking.add(ref)
        return shown, unsure or not started
    if judged and ran:
        await _record_use(
            checks,
            knowledge,
            entry,
            validity,
            shadow_view,
            ran,
            now,
            applicable=applicable,
            judged=judged_ids,
            acknowledged=acked_ids,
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
    record: bool,
    blocked_by: frozenset[str] = frozenset(),
    applicable: Sequence[KnowledgeCheck] = (),
    basis: _BasisSeen | None = None,
    judged_ids: frozenset[str] = frozenset(),
    acknowledged: frozenset[str] = frozenset(),
    flagged: frozenset[str] = frozenset(),
    known_flags: Mapping[str, KnowledgeFlag] | None = None,
    view: KnowledgeValidity | None = None,
) -> bool:
    """Leave ``proceeding`` running on ``subject`` after the use; whether every one of
    them is now being rechecked, by a run started here or one already in flight.

    Nothing waits: each group (:func:`_groups`: the rechecks together, each other check
    alone) takes slots for all of its checks now, or none of it is started (no slot is
    waited for, so a burst of uses queues nothing), and each runs within its own timeout.
    While any check of a group runs on the revision (waited for, proceeding or
    scheduled), the group counts as in flight and isn't started again. ``ran`` are the waited verdicts of the same use;
    with ``record`` the run records what they and its own checks found.
    """

    checks = binding.checks
    ref = subject.ref
    loop = asyncio.get_running_loop()
    if binding.rechecks.sealed:
        return False
    started: list[_Started] = []
    landings: list[Callable[[], None]] = []
    all_started = True
    for group in _groups(checks, proceeding):
        landed = checks._claim(_run_key(check, ref, knowledge) for check in group)
        if landed is None:
            # Being rechecked already; that run records its own verdicts.
            continue
        # A check allowed to wait longer at use holds scheduled slots too, here as when
        # the use waits for it, so such checks never take more than the scheduled share.
        share = any(check.at_use_wait_seconds is not None for check in group)
        size = checks._group_slots(len(group), share)
        if not _try_slots(checks, share, size):
            landed()
            all_started = False
            _LOG.warning(
                "Knowledge check %s found no free slot to recheck %s@%d in the background.",
                ", ".join(repr(check.id) for check in group),
                ref.entry_id,
                ref.revision,
            )
            continue
        landings.append(landed)
        # Each check's own timeout starts with its turn; the group is bounded by its
        # checks' timeouts run back to back.
        ends = loop.time() + sum(checks._timeout(check) for check in group)
        started += _launch(checks, group, subject, share, size, ends)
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
            record=record,
            blocked_by=blocked_by,
            applicable=applicable,
            basis=basis,
            judged_ids=judged_ids,
            acknowledged=acknowledged,
            flagged=flagged,
            known_flags=known_flags,
            view=view,
        )
    )
    run.add_done_callback(functools.partial(_recheck_ended, started, landings))
    tasks = [run.task for run in started]
    if not (binding.rechecks.add(run, tasks) and checks._rechecks.add(run, tasks)):
        # Closed between the look above and now: it records nothing.
        run.cancel()
        return False
    return all_started


def _recheck_ended(
    started: Sequence[_Started],
    landings: Sequence[Callable[[], None]],
    run: asyncio.Task[Any],
) -> None:
    """A background recheck ended, however: its checks are no longer in flight, and any
    it never got to wait for (cancelled before it started) are cancelled, unless a
    cancellation is already pending in them."""

    for landed in landings:
        landed()
    for check_run in started:
        cancel_once(check_run.task)
    if not run.cancelled() and run.exception() is not None:
        _LOG.warning(
            "A knowledge recheck left running after its use failed: %s",
            type(run.exception()).__name__,
        )


async def _record_recheck(
    binding: KnowledgeCheckBinding,
    started: Sequence[_Started],
    subject: KnowledgeCheckSubject,
    *,
    knowledge: Any,
    session_id: str | None,
    ran: Sequence[tuple[KnowledgeCheck, KnowledgeCheckVerdict]],
    record: bool,
    blocked_by: frozenset[str] = frozenset(),
    applicable: Sequence[KnowledgeCheck] = (),
    basis: _BasisSeen | None = None,
    judged_ids: frozenset[str] = frozenset(),
    acknowledged: frozenset[str] = frozenset(),
    flagged: frozenset[str] = frozenset(),
    known_flags: Mapping[str, KnowledgeFlag] | None = None,
    view: KnowledgeValidity | None = None,
) -> None:
    """Wait for the checks a use left running and record their verdicts as a waited use
    would, through _record_judgements, when the use found nothing wrong (``record``), at the use's time and in its reader's scope (``knowledge``). It holds the
    session's id, never the session: the session may have ended by now.

    A revision that stopped being current or active meanwhile gets nothing: the verdict
    is about a revision no longer shown. Cancelled (the application shuts down), it
    records nothing more and ends once its checks have.
    """

    checks = binding.checks
    ref = subject.ref
    now = subject.checked_at
    # What the use decided with (_shadowed); the store's record is the subject's.
    view = subject.validity if view is None else view
    try:
        verdicts = list(
            await asyncio.gather(
                *(_verdict(checks, run, subject, reader=knowledge) for run in started)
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
            for check, *_ in started:
                checks._keep_wrong(_run_key(check, ref, knowledge), None)
            return
        background = [(run.check, verdict) for run, verdict in zip(started, verdicts, strict=True)]
        # Whether every check left running found it still correct (or repeated an
        # already-acknowledged finding).
        clean = True
        wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
        bg_acked: set[str] = set()
        for check, verdict in background:
            # A recheck's verdict is tied to the fingerprints its use saw, as when waited.
            seen = basis if checks._fresh_for(check) == UNTIL_CHANGED else None
            if verdict.outcome == "wrong":
                finding = _finding(check, ref, verdict)
                writer = binding.writer if binding.writer is not None else binding.notices
                accepted = _accepted_flag(known_flags or {}, finding, writer)
                if accepted is not None:
                    # Repeats the acknowledged finding read before this check started:
                    # verify it still stands instead of raising over a concurrent reopen.
                    status, _ = await _verify_accepted_flag(accepted, binding.notices)
                    if status == "still_accepted":
                        bg_acked.add(check.id)
                        checks._remember(
                            session_id, check, ref, _Remembered(now, basis=seen), reader=knowledge
                        )
                        checks._keep_wrong(_run_key(check, ref, knowledge), None)
                    else:
                        clean = False
                    continue
                flag = await _raise(binding, finding, now, store=knowledge)
                if flag.status == "acknowledged":
                    bg_acked.add(check.id)
                    checks._remember(
                        session_id, check, ref, _Remembered(now, basis=seen), reader=knowledge
                    )
                    checks._keep_wrong(_run_key(check, ref, knowledge), None)
                else:
                    checks._remember(
                        session_id, check, ref, _Remembered(now, flag, seen), reader=knowledge
                    )
                    if binding.notices is None:
                        # No later use could read the flag back: nothing kept it.
                        checks._keep_wrong(_run_key(check, ref, knowledge), _Remembered(now, flag))
                    clean = False
                    wrong.append((check, verdict))
            elif verdict.outcome == "still_correct":
                checks._remember(
                    session_id, check, ref, _Remembered(now, basis=seen), reader=knowledge
                )
                checks._keep_wrong(_run_key(check, ref, knowledge), None)
            else:
                clean = False
                if asks(checks, check, verdict):
                    await ask_about_cannot_tell(
                        binding.writer, binding.notices, ref, verdict, knowledge=knowledge
                    )
        if any(verdict.correction is not None for _, verdict in wrong):
            # Every flag is raised first, as at a waited use: a correction that is
            # published moves the entry on, and the other verdicts are about the revision
            # it replaced. Nothing waits on this run, so it settles them to the end.
            await _settle_corrections(checks, knowledge, subject.entry, wrong, now)
        every = [*ran, *background]
        all_acked = acknowledged | bg_acked
        judged = (
            judged_ids
            | bg_acked
            | {check.id for check, verdict in background if verdict.outcome == "still_correct"}
        )
        # A change found here that a spared check watches makes that check due on the
        # next use, which runs it (_owe_watchers); the use that left this running already
        # showed the revision as being rechecked.
        _owe_watchers(checks, knowledge, view, every, applicable, judged, flagged)
        # The use's flags in force, but for the kept verdicts of checks this run found
        # the revision still correct with (a check that stood never supersedes one).
        superseded = bg_acked | {
            check.id for check, verdict in background if verdict.outcome == "still_correct"
        }
        if clean and record and blocked_by <= superseded and not _disagree(every, ref):
            unjudged = [check for check in applicable if check.id not in judged]
            # As a waited use would: the plain floor counts from here in this process
            # when every plain check judged it, finding nothing changed, and every
            # recheck judged it too. One that got no slot never earns it for the others.
            here = _here(_reader_identity(knowledge))
            if (
                here is not None
                and not checks._until_changed(unjudged)
                and _plain_floor_earned(checks, applicable, every, view, judged)
            ):
                checks._watched_now(here, ref, now)
            await _record_use(
                checks,
                knowledge,
                subject.entry,
                subject.validity,
                view,
                every,
                now,
                applicable=applicable,
                judged=judged,
                acknowledged=all_acked,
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
        left = [run.task for run in started if not run.task.done()]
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
    result = KnowledgeAtUseVerdicts()
    if not wanted:
        return result
    loop = asyncio.get_running_loop()
    now = checks.now()
    existing: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] | None = None
    if binding.notices is not None:
        try:
            async with asyncio.timeout(flag_timeout_seconds):
                await result.read_flags(binding.notices, knowledge, wanted)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # Raising is idempotent and keeps a person's answer, so checking without
            # knowing the flags already raised is safe; only the marks need saying.
            _LOG.warning(
                "Knowledge flags could not be read before checking: %s", type(error).__name__
            )
        else:
            existing = {
                ref: [seen.flag for seen in listed.values()] for ref, listed in result.seen.items()
            }
    if not binding.active:
        # No check runs at use (``at_use=False``); what the checks recorded, the flags
        # just read, is still shown.
        return result
    deadline = loop.time() + checks.deadline_seconds
    # Store calls go a few at a time; the checks are bounded across the whole process by
    # the registry's slots. A revision no check applies to, or a fresh one, never waits
    # behind another revision's checks. The flags the result raises take turns of their own,
    # as many at once, so neither store waits on the other.
    limited = _LimitedReader(
        knowledge,
        asyncio.Semaphore(checks.max_concurrency),
        asyncio.Semaphore(checks.max_concurrency),
        result,
    )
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
                recorder=knowledge,
                facts=result,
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
    tasks = {asyncio.ensure_future(one(ref)): ref for ref in wanted}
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
        result.waited.add(tasks[task])
    if pending:
        _LOG.warning("Knowledge checks on %d revisions passed their deadline.", len(pending))
    for task in done:
        ref = tasks[task]
        flags, unsure = task.result()
        for flag in flags:
            # Among them what this session or registry remembers.
            result.saw(flag)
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
    max_entries: int | None = None,
    pass_deadline_seconds: float = DEFAULT_KNOWLEDGE_CHECK_PASS_DEADLINE_SECONDS,
    writer: NoticeWriter | None = None,
    id: str = "cayu.knowledge-checks",
    version: str = "1",
) -> KnowledgeFlagProducer:
    """A producer for ``KnowledgeFlagMaintenance`` that runs the registered checks.

    Each pass reads the active entries in ``namespace`` and ``labels``,
    runs the checks that apply to each and are due (no confirmation within their
    freshness, or a flag of their own to recheck), records a confirmation when every check
    run on a revision finds it still correct, and finds each wrong verdict as a
    ``contradiction`` with its evidence. A check that can't tell, or wasn't due, keeps the
    flags it raised on that revision; the pass resolves the others it no longer finds.
    With ``max_entries`` left out it reads every one, a list page at a time, so it holds
    one page of entries (rows, each entry whole), the ones its checks are on, its
    findings and the ids it covered, and a pass from the top to the end whose every check
    got a slot in time is complete. A pass cut short by its deadline remembers where it stopped,
    and the next pass of this producer goes on from there to the end, incomplete, before
    the one after starts at the top again, so later passes reach the rest.
    ``max_entries`` caps a pass at that many entries, any positive number the application
    derives, such as what is left of a budget divided by one check's cost: nothing Cayu or a
    store imposes bounds it, and the pass then holds that many entries in memory.
    Past ``max_entries`` the scan is incomplete and resolves no flag on a current, active
    revision; flags on entries that are gone or on revisions no longer current or active
    still settle. ``pass_deadline_seconds`` bounds a pass's time either way. Register the
    checks before building it: the producer owns the reasons they own then.

    Its checks take at most half the registry's slots (the scheduled share; with one slot,
    that slot, shared with checks at use), so with two or more slots checks at use always
    find room; it works on as many entries at once as that share. A check
    waits for a slot at most ``SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS``, never past
    the pass's deadline, then runs within its own timeout; a check that ignores
    cancellation isn't waited for. No entry is started after ``pass_deadline_seconds``
    (15 minutes by default): the scan is then incomplete, so no flag on a current, active
    revision is resolved on its strength, and each pass starts at a random point so the next one reaches what this
    one missed (with no ``max_entries``, where the last one stopped). Slot waits are cut at the deadline, so a pass takes at most the deadline
    plus one check timeout, beyond store calls in flight, which aren't timed here, as in
    any flag pass.
    """

    if not isinstance(checks, KnowledgeChecks):
        raise TypeError("checks must be KnowledgeChecks.")
    if not isinstance(notices, NoticeStore):
        raise TypeError("notices must be a NoticeStore.")
    if max_entries is not None and (type(max_entries) is not int or max_entries < 1):
        raise ValueError("max_entries must be a positive int or None.")
    reasons = checks.reasons
    if not reasons:
        raise ValueError("Register at least one check before building its producer.")
    # The registry's own reason, whatever the setting: only a person or a new revision
    # settles its flags, never a pass covering the entry (settle_only); producers share it.
    reasons |= {RECHECK_CANNOT_TELL_REASON}
    pass_deadline = _seconds(pass_deadline_seconds, "pass_deadline_seconds", maximum=86_400)
    scope_labels = dict(labels or {})
    reader = scoped_knowledge_reader(store, access_scope)

    # Where a pass with no cap that ran out of time stopped: the list position after the
    # last entry it started, or after the last row of the last page it read through.
    # Kept in memory only; a new process starts from the top.
    resume: str | None = None

    async def scan_every() -> KnowledgeFlagScan:
        nonlocal resume
        now = checks.now()
        pass_writer = writer if writer is not None else _current_flag_maintenance_writer()
        loop = asyncio.get_running_loop()
        ends = loop.time() + pass_deadline
        limit = asyncio.Semaphore(checks._scheduled_slots.limit)
        turns = asyncio.Semaphore(checks.max_concurrency)
        skip = functools.partial(checks.is_exempt, trigger="scheduled")
        # A pass that goes on from where the last one stopped reads to the end of the list
        # and is incomplete, since it didn't read the top; the next pass starts at the top.
        # Only a pass from the top to the end that checks everything can be complete.
        start = resume
        position = start
        covered: set[str] = set()
        findings: list[KnowledgeFlagFinding] = []
        running: set[asyncio.Task[None]] = set()
        # Entries a check of which got no slot in time. Only this pass's own calls are
        # handed the list, so no other check (one at use inside a check, say) adds to it.
        refused: list[str] = []

        def left() -> float:
            return ends - loop.time()

        async def one(
            entry: KnowledgeEntry,
            existing: Mapping[KnowledgeRevisionRef, Mapping[str, KnowledgeFlag]],
        ) -> None:
            try:
                findings.extend(
                    await _scan_entry(
                        checks,
                        entry,
                        reader,
                        existing,
                        now,
                        ends,
                        turns,
                        notices=notices,
                        writer=pass_writer,
                        refused=refused,
                    )
                )
            finally:
                limit.release()

        async def read() -> bool:
            """Check each entry from ``position`` to the end of the list; whether it got
            there with time to start each entry."""
            nonlocal position
            while True:
                # Below the floor no check could be started (MIN_KNOWLEDGE_CHECK_SECONDS).
                if left() < MIN_KNOWLEDGE_CHECK_SECONDS:
                    return False
                result = await store.list_entries(
                    _active_entries_query(namespace, scope_labels, position),
                    access_scope=access_scope,
                )
                # An entry that moved in the list while the pass ran is checked once.
                page = [
                    item.entry
                    for item in result.entries
                    if item.entry.status == KnowledgeStatus.ACTIVE
                    and item.entry.id not in covered
                    and not skip(item.entry)
                ]
                existing = await _existing_flags(page)
                for entry in page:
                    await limit.acquire()
                    if left() < MIN_KNOWLEDGE_CHECK_SECONDS:
                        limit.release()
                        return False
                    # A check that raised fails the pass, as when entries are checked at once.
                    for task in [task for task in running if task.done()]:
                        running.discard(task)
                        task.result()
                    covered.add(entry.id)
                    position = encode_knowledge_list_cursor(entry)
                    running.add(asyncio.create_task(one(entry, existing)))
                if not (result.truncated and result.entries):
                    # A page cut short by its byte bound with no entry on it can't advance.
                    return not result.truncated
                # Read through, exempt rows included, so a later pass starts past them.
                position = encode_knowledge_list_cursor(result.entries[-1].entry)

        try:
            reached_end = await read()
            await asyncio.gather(*running)
        except BaseException:
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            raise
        complete = start is None and reached_end and not refused
        # A check that got no slot leaves the pass incomplete but doesn't hold its place:
        # the position moves on as for any started entry, so a later entry is never
        # starved by one whose checks can't all fit, and the pass from the top retries it.
        if reached_end:
            resume = None
        else:
            resume = position
            _LOG.warning(
                "The knowledge check pass stopped after %d entries; the next goes on from there.",
                len(covered),
            )
        return KnowledgeFlagScan(
            findings=tuple(findings), complete=complete, covered=frozenset(covered)
        )

    async def _existing_flags(
        entries: list[KnowledgeEntry],
    ) -> dict[KnowledgeRevisionRef, dict[str, KnowledgeFlag]]:
        existing: dict[KnowledgeRevisionRef, dict[str, KnowledgeFlag]] = {}
        if not entries:
            return existing
        store_flags = await StoreFlags.of(notices, store)
        found_flags = await store_flags.current(
            [KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision) for entry in entries],
            statuses=("open", "acknowledged"),
        )
        for listed in found_flags.values():
            for flag in listed:
                if flag.reason in reasons:
                    existing.setdefault(flag.ref, {})[flag.reason] = flag
        return existing

    async def scan() -> KnowledgeFlagScan:
        if max_entries is None:
            return await scan_every()
        now = checks.now()
        pass_writer = writer if writer is not None else _current_flag_maintenance_writer()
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
        existing = await _existing_flags(entries)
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
                    checks,
                    entry,
                    reader,
                    existing,
                    now,
                    ends,
                    turns,
                    notices=notices,
                    writer=pass_writer,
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

    return KnowledgeFlagProducer(
        id=id,
        version=version,
        reasons=reasons,
        scan=scan,
        settle_only=frozenset({RECHECK_CANNOT_TELL_REASON}),
    )


def _kept(flags: Iterable[KnowledgeFlag]) -> list[KnowledgeFlagFinding]:
    """Findings that keep flags as they are, for a check that couldn't say this time."""

    return [
        KnowledgeFlagFinding(
            ref=flag.ref,
            reason=flag.reason,
            title=flag.title,
            text=flag.text,
            severity=flag.notice.severity,
            audience=knowledge_flag_audience(flag),
            keeps=True,
        )
        for flag in flags
    ]


def _own_flags(check: KnowledgeCheck, flagged: Mapping[str, KnowledgeFlag]) -> list[KnowledgeFlag]:
    return [flagged[reason] for reason in sorted(check.reasons) if reason in flagged]


def _has_open_flag(check: KnowledgeCheck, flagged: Mapping[str, KnowledgeFlag]) -> bool:
    return any(flag.status == "open" for flag in _own_flags(check, flagged))


def _acknowledged_at(
    check: KnowledgeCheck, flagged: Mapping[str, KnowledgeFlag]
) -> datetime | None:
    """Latest acknowledgement time when every flag of ``check``'s own on the revision is
    acknowledged; ``None`` when it has none or any is open."""

    own = _own_flags(check, flagged)
    if not own or any(flag.status == "open" for flag in own):
        return None
    times = [flag.notice.acknowledged_at for flag in own if flag.notice.acknowledged_at is not None]
    return max(times) if times else None


def _with_acknowledged_renewals(
    validity: KnowledgeValidity,
    applicable: Iterable[KnowledgeCheck],
    flagged: Mapping[str, KnowledgeFlag],
) -> KnowledgeValidity:
    """``validity`` with each check whose flags on the revision are all acknowledged
    renewed at its latest acknowledgement time, so its ordinary freshness decides at use."""

    updates: dict[str, datetime] = {}
    for check in applicable:
        ack_at = _acknowledged_at(check, flagged)
        if ack_at is None:
            continue
        existing = validity.renewed.get(check.id)
        if existing is None or ack_at > existing:
            updates[check.id] = ack_at
    if not updates:
        return validity
    return validity.model_copy(update={"renewed": {**validity.renewed, **updates}})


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
    writer: NoticeWriter | None = None,
    refused: list[str] | None = None,
) -> list[KnowledgeFlagFinding]:
    """The findings for one current revision, by the same decision as at use, except that a
    check with a flag of its own on the revision always reruns to see if the cause is gone,
    there is no session, the plain floor is an hour (use covers the entries people use),
    and an ``UNTIL_CHANGED`` check on a revision whose change nothing shows reruns once
    its confirmation is a day old. A correction published now raises its flag in
    ``notices`` first: the pass raises flags only on current revisions, and the flag is
    the record of what the check found."""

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
    # As at use: a check with a flag of its own never holds the window open.
    renewing = [check for check in windowed if not _own_flags(check, flagged)]
    fresh = (
        not failed
        and bool(renewing)
        and checks._within(checks._windowed_renewed_at(renewing, validity), window, now)
    )
    until_changed = checks._until_changed(applicable)
    # Renewed within the scheduled floor: use covers the entries people use, so plain
    # checks that set no freshness, and rechecks, wait.
    recent = not failed and checks._recently_watched(
        _reader_identity(reader),
        ref,
        checks._plain_renewed_at(applicable, validity),
        _PLAIN_FLOOR_SCHEDULED,
        now,
    )
    ran: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    wrong: list[tuple[KnowledgeCheck, KnowledgeCheckVerdict]] = []
    wrong_findings: list[KnowledgeFlagFinding] = []
    # Checks that found the same finding a person already said is still correct.
    acknowledged: set[str] = set()
    # Wrong on a finding a person didn't say is still correct, or couldn't tell.
    unsettled = False
    # Ran and couldn't tell, or wrong on a new or changed finding: something new about
    # the source. A check that never ran (no slot, out of time) says nothing.
    news = bool(failed)

    async def run(to_run: list[KnowledgeCheck]) -> None:
        nonlocal unsettled, news
        # As at use: a held agent's recheck isn't started, and counts as can't tell.
        held = [check for check in to_run if checks._recheck_held(check, ref, reader, now)]
        for check in held:
            findings.extend(_kept(_own_flags(check, flagged)))
            unsettled = True
        to_run = [check for check in to_run if check not in held]
        if not to_run:
            return
        verdicts = await _run_checks(
            checks,
            to_run,
            subject,
            reader=reader,
            wait_until=wait_until,
            turns=turns,
            refused=refused,
        )
        effective_writer = writer if writer is not None else notices
        for check, verdict in zip(to_run, verdicts, strict=True):
            ran.append((check, verdict))
            if verdict.outcome == "wrong":
                finding = _finding(check, ref, verdict)
                accepted = _accepted_flag(flagged, finding, effective_writer)
                if accepted is not None:
                    status, live_flag = await _verify_accepted_flag(accepted, notices)
                    if status == "still_accepted":
                        findings.extend(_kept([accepted]))
                        acknowledged.add(check.id)
                    elif status == "reopened" and live_flag is not None:
                        findings.extend(_kept([live_flag]))
                        news = True
                        unsettled = True
                    else:
                        if status == "unknown" or (
                            live_flag is not None and live_flag.status == "acknowledged"
                        ):
                            findings.extend(_kept([live_flag or accepted]))
                        unsettled = True
                else:
                    existing_flag = flagged.get(finding.reason)
                    findings.append(finding)
                    news = news or existing_flag is None or existing_flag.status == "acknowledged"
                    unsettled = True
                    wrong.append((check, verdict))
                    wrong_findings.append(finding)
            elif verdict.outcome == "cannot_tell":
                findings.extend(_kept(_own_flags(check, flagged)))
                unsettled = True
                news = news or verdict is not _NOT_RUN
                # Raised by the pass, through its writer, when the record allows it.
                if (
                    asks(checks, check, verdict)
                    and notices is not None
                    and await may_ask(
                        await StoreFlags.of(notices, reader),
                        ref,
                        flagged.values(),
                    )
                ):
                    findings.append(cannot_tell_finding(ref, verdict))

    # A fresh revision runs its EVERY_USE checks and the checks with a flag of their own on
    # it, to see whether the cause is gone; otherwise every applicable check runs.
    # UNTIL_CHANGED checks are decided once those have run.
    # A check a change withheld earlier waits on runs, whatever would spare it.
    owed = checks._owed_checks(_reader_identity(reader), ref)
    first = [
        check
        for check in applicable
        if check not in until_changed
        and (
            _own_flags(check, flagged)
            or check.id in owed
            or (not (fresh and check in windowed) and not (recent and checks._plain_default(check)))
        )
    ]
    if first:
        await run(first)
    # As at use: a check spared by its freshness runs when an item it watches changed.
    spared = [check for check in applicable if check not in until_changed and check not in first]
    await _wake_watchers(checks, spared, validity, ran, run)
    checks._warn_if_noisy(validity, [verdict for _, verdict in ran], now)
    # The checks that judged the revision in this pass (_judged_verdicts).
    judged_ids: set[str] = set()
    later: list[KnowledgeCheck] = []
    if until_changed:
        # As at use; a finding repeated on a flag already raised is nothing new. A plain
        # check's open, unacknowledged flag stays shown unless that check now found the
        # revision still correct (one that got no slot, or couldn't tell, leaves it), so
        # a recheck could neither clear it nor confirm the revision.
        found = {check.id: verdict for check, verdict in ran}
        shown_wrong = any(
            flag.status == "open"
            for check in [*applicable, *failed]
            if check not in until_changed
            and getattr(found.get(check.id), "outcome", None) != "still_correct"
            for flag in _own_flags(check, flagged)
        )
        refreshed = _refreshed_now([verdict for _, verdict in ran])
        news = news or _refresh_conflict(ran) is not None
        for check in until_changed:
            if _own_flags(check, flagged):
                later.append(check)
                continue
            standing = checks._recheck_standing(
                check,
                validity,
                refreshed=refreshed,
                news=news,
                shown_wrong=shown_wrong,
                recent=recent,
                not_run=[plain for plain, verdict in ran if verdict is _NOT_RUN],
                trigger="scheduled",
                now=now,
            )
            if standing == "stands":
                judged_ids.add(check.id)
            elif standing == "held":
                # A change it hasn't judged, inside its floor: as if it couldn't tell, so
                # nothing is recorded that it would then stand on.
                unsettled = True
            elif standing == "run":
                later.append(check)
    if later:
        await run(later)
        await _wake_watchers(checks, spared, validity, ran, run)
    if not ran:
        return findings
    # A person's "still correct" on the same finding judges the revision as the check saying so would.
    judged_ids |= acknowledged
    judged_ids.update(check.id for check, verdict in ran if verdict.outcome == "still_correct")
    open_own = {
        check.id
        for check in applicable
        if any(flag.status == "open" for flag in _own_flags(check, flagged))
    }
    if _owe_watchers(checks, reader, validity, ran, applicable, judged_ids, open_own):
        # A change some watching check hasn't judged: nothing is recorded as if it had.
        unsettled = True
    # What the checks that ran found is recorded when none found it wrong (but on a
    # reason a person said is still correct) or couldn't tell: a new confirmation when
    # every applicable check judged it now, EVERY_USE ones included, or stands because
    # nothing changed; otherwise each one's own renewal (_record_judgements).
    judged = not failed and not unsettled
    if _disagree(ran, ref):
        # As if both couldn't tell: nothing is recorded, and their flags stay.
        judged = False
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
            store_id = await knowledge_reader_store_id(reader, strict=True)
            for finding in wrong_findings:
                await _record(
                    writer if writer is not None else notices,
                    finding,
                    store_id,
                    reader=notices,
                )

        await _settle_corrections(
            checks, reader, entry, wrong, now, flag=None if notices is None else record_all
        )
    if judged:
        await _record_judgements(
            checks,
            reader,
            validity,
            ran,
            now,
            applicable=applicable,
            unjudged=[check for check in applicable if check.id not in judged_ids],
            acknowledged=acknowledged,
        )
    return findings


# ---------------------------------------------------------------------------
# The check Cayu ships
# ---------------------------------------------------------------------------


class _DatePassed:
    """The shipped check's run: it decides from the entry alone and reads nothing."""

    def __init__(self, reason: str) -> None:
        self._reason = reason

    async def __call__(self, subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        until = subject.validity.valid_until
        assert until is not None
        return KnowledgeCheckVerdict.wrong(
            self._reason,
            KnowledgeContradictionEvidence(
                source="valid_until",
                summary=f"It was expected to hold until {until.isoformat()}, which has passed.",
            ),
            title="Its valid-until date has passed",
        )


def valid_until_check(
    *,
    reason: str = VALID_UNTIL_PASSED_REASON,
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

    return KnowledgeCheck(
        id=id,
        reasons=frozenset({reason}),
        run=_DatePassed(reason),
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
    "DEFAULT_KNOWLEDGE_CHECK_PASS_DEADLINE_SECONDS",
    "DEFAULT_KNOWLEDGE_CHECK_TIMEOUT_SECONDS",
    "DEFAULT_PLAIN_FLOOR",
    "DEFAULT_RECHECK_FLOOR",
    "DEFAULT_UNWATCHED_FLOOR",
    "EVERY_USE",
    "MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS",
    "MAX_REMEMBERED_SESSION_VERDICTS",
    "MIN_KNOWLEDGE_CHECK_SECONDS",
    "RECHECK_CANNOT_TELL_REASON",
    "SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS",
    "UNTIL_CHANGED",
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
