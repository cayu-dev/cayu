"""Knowledge flags: a person should look again at one exact knowledge revision.

Kept knowledge can go out of date without anything in the store changing: the product
it names is discontinued, its dates have passed, or people keep overriding the answers it
led to. A flag records that one revision may no longer hold, and why, until a person
answers it::

    from cayu.knowledge.flags import raise_knowledge_flag

    await raise_knowledge_flag(
        app,
        KnowledgeRevisionRef(entry_id="returns-policy", revision=3),
        "sku_discontinued",
        "Returns policy names a discontinued product",
        text="SKU 4411 is no longer in the product catalog.",
    )

A flag is an inbox notice (``cayu.notices``) whose key names the entry, its revision and
the reason, so it needs no storage of its own and shows wherever notices do: the inbox,
``cayu inbox``, and the human-attention handoff. The answers are the notice's:

- the person keeps the entry as it is by acknowledging the flag (``cayu inbox
  acknowledge``). Raising the same flag again then keeps it acknowledged, so a confirmed
  revision isn't flagged again for the same reason;
- editing the entry publishes a new revision, and retiring it archives the revision. Either
  way the flag is about a revision that is no longer current, and whoever raised it resolves
  it (``resolve_knowledge_flag``; ``KnowledgeMaintenancePass`` does this for its own
  producers).

A flag never changes the entry. Its title and text are shown to everyone who sees the
inbox, so they should say what changed without copying private content.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Collection, Iterable
from hashlib import sha256
from typing import Any, Protocol
from urllib.parse import quote, unquote

from pydantic import BaseModel, ConfigDict

from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.notices import (
    MAX_NOTICE_KEY_PREFIXES,
    NOTICE_RECORD_MAX_BYTES,
    NOTICE_TEXT_AUDIENCE_UNKNOWN,
    Notice,
    NoticeSeverity,
    NoticeStatus,
    NoticeStore,
    notice_text_audience,
)

#: Every flag's notice key starts with this.
KNOWLEDGE_FLAG_KEY_PREFIX = "knowledge-flag:"
#: Longest reason code, in characters. With the longest entry id and revision, a flag key
#: stays within the notice key limit.
KNOWLEDGE_FLAG_REASON_MAX_CHARS = 64
# Entry ids whose percent-encoded form is longer use the compact base64 form instead.
_QUOTED_MAX = 256
# Notices read per page while listing flags.
_PAGE = 200
_REASON = re.compile(r"[a-z0-9][a-z0-9_.-]*\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_KEY = re.compile(r"knowledge-flag:([^@:]+)@([1-9][0-9]*):([a-z0-9][a-z0-9_.-]*)\Z")


class KnowledgeFlag(BaseModel):
    """One flag: the revision it is about, why, and the notice that carries it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: KnowledgeRevisionRef
    reason: str
    notice: Notice

    @property
    def status(self) -> NoticeStatus:
        """``open`` until a person answers it, ``acknowledged`` once they confirmed the
        entry is still correct, ``resolved`` once the revision is no longer current."""

        return self.notice.status

    @property
    def title(self) -> str:
        return self.notice.title

    @property
    def text(self) -> str | None:
        return self.notice.text


class NoticeWriter(Protocol):
    """Anything that raises and resolves notices: a ``NoticeStore`` or a ``CayuApp``.

    Raising through the app also tells its human-attention handoff.
    """

    async def raise_notice(
        self,
        key: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
        reopen: int | None = None,
        text_audience: str | None = None,
    ) -> Notice: ...

    async def resolve_notice(self, key: str, *, seen: Notice | None = None) -> Notice | None: ...


def knowledge_flag_reason(value: object) -> str:
    """Validate a reason code: lowercase letters, digits, ``_``, ``.`` and ``-``."""

    if type(value) is not str:
        raise TypeError("reason must be a string.")
    if len(value) > KNOWLEDGE_FLAG_REASON_MAX_CHARS or _REASON.match(value) is None:
        raise ValueError(
            "reason must be a code of lowercase letters, digits, '_', '.' and '-', "
            f"at most {KNOWLEDGE_FLAG_REASON_MAX_CHARS} characters."
        )
    return value


def _entry_part(entry_id: str) -> str:
    # Percent-encoding keeps '@' and ':' out of the entry part, so a key splits one way,
    # and keeps ordinary ids readable. An id that would grow past _QUOTED_MAX bytes (long,
    # or mostly non-ASCII) is base64url instead, marked by '=', which percent-encoding never
    # leaves in an id; so each id has exactly one form.
    quoted = quote(entry_id, safe="")
    if len(quoted) <= _QUOTED_MAX:
        return quoted
    return "=" + base64.urlsafe_b64encode(entry_id.encode("utf-8")).decode("ascii").rstrip("=")


def _entry_id(part: str) -> str:
    if not part.startswith("="):
        return unquote(part)
    encoded = part[1:]
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8")


def _entry_prefix(entry_id: str) -> str:
    return f"{KNOWLEDGE_FLAG_KEY_PREFIX}{_entry_part(entry_id)}@"


def knowledge_flag_key(ref: KnowledgeRevisionRef, reason: str) -> str:
    """The notice key of the flag on ``ref`` for ``reason``."""

    return f"{_entry_prefix(ref.entry_id)}{ref.revision}:{knowledge_flag_reason(reason)}"


def parse_knowledge_flag_key(key: str) -> tuple[KnowledgeRevisionRef, str] | None:
    """The revision and reason a notice key flags, or ``None`` for any other notice."""

    match = _KEY.match(key)
    if match is None:
        return None
    entry_id, revision, reason = match.groups()
    try:
        return KnowledgeRevisionRef(entry_id=_entry_id(entry_id), revision=int(revision)), reason
    except ValueError:
        # Not a key this module wrote, such as a malformed entry part.
        return None


def knowledge_flag(notice: Notice) -> KnowledgeFlag | None:
    """The flag a notice carries, or ``None`` when it is some other notice."""

    parsed = parse_knowledge_flag_key(notice.key)
    if parsed is None:
        return None
    ref, reason = parsed
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice)


async def raise_knowledge_flag(
    notices: NoticeWriter,
    ref: KnowledgeRevisionRef,
    reason: str,
    title: str,
    *,
    text: str | None = None,
    severity: NoticeSeverity = "warning",
    reopen: int | None = None,
    audience: str | None = None,
) -> KnowledgeFlag:
    """Flag ``ref`` for ``reason``. Idempotent: an open or acknowledged flag is updated.

    ``reopen`` names an acknowledged occurrence to ask about again: while the flag is
    still that occurrence, it opens as a new one (``NoticeStore.raise_notice``).
    ``audience`` (:func:`knowledge_evidence_audience`) says who the text may be shown to;
    it is written with the text every time, so raising again replaces both.
    """

    key = knowledge_flag_key(ref, reason)
    if audience is None:
        notice = await notices.raise_notice(key, title, text=text, severity=severity, reopen=reopen)
    else:
        notice = await notices.raise_notice(
            key,
            title,
            text=text,
            severity=severity,
            reopen=reopen,
            text_audience=audience,
        )
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice)


_AUDIENCE_VERSION = 1
#: Each recorded scope keeps a digest of each resource predicate, never the predicate: a
#: reader covers the scope only if every one of its own predicates' digests is there.
_PREDICATE_DIGESTS = "resource_constraint_sha256"


def _recorded_scope(scope: KnowledgeAccessScope) -> str:
    dumped = scope.model_dump(mode="json")
    predicates = dumped.pop("resource_constraints", ())
    if predicates:
        dumped[_PREDICATE_DIGESTS] = sorted(
            {sha256(predicate.encode("utf-8")).hexdigest() for predicate in predicates}
        )
    return json.dumps(dumped, sort_keys=True, separators=(",", ":"))


def _audience_of(recorded: Iterable[str]) -> str:
    audience = json.dumps(
        {
            "version": _AUDIENCE_VERSION,
            "scopes": [json.loads(scope) for scope in sorted(set(recorded))],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    if len(audience.encode("utf-8")) > NOTICE_RECORD_MAX_BYTES:
        # Past what a notice keeps beside its record: as if what was read can't be told.
        return knowledge_evidence_audience(None)
    return audience


def knowledge_evidence_audience(scopes: Iterable[KnowledgeAccessScope] | None) -> str:
    """Who evidence found with knowledge reads made in ``scopes`` may be shown to: a
    reader whose scope covers every one of them. A scope's resource predicates are kept
    only as digests, which a reader's own predicates' digests must all be among. ``None``
    when what was read can't be told, which only a reader of all knowledge covers."""

    listed = [KnowledgeAccessScope.privileged()] if scopes is None else list(scopes)
    return _audience_of(_recorded_scope(scope) for scope in listed)


def _recorded_scopes(audience: object) -> list[str] | None:
    """The scopes ``audience`` records, canonical, or ``None`` when it isn't an audience."""

    if type(audience) is not str or len(audience.encode("utf-8")) > NOTICE_RECORD_MAX_BYTES:
        return None
    try:
        recorded = json.loads(audience)
        if set(recorded) != {"version", "scopes"} or recorded["version"] != _AUDIENCE_VERSION:
            return None
        scopes = []
        for item in recorded["scopes"]:
            digests = sorted(set(item.pop(_PREDICATE_DIGESTS, [])))
            if not all(_DIGEST.fullmatch(digest) for digest in digests):
                return None
            scope = json.loads(_recorded_scope(KnowledgeAccessScope.model_validate(item)))
            scope |= {_PREDICATE_DIGESTS: digests} if digests else {}
            scopes.append(json.dumps(scope, sort_keys=True, separators=(",", ":")))
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
        return None
    return scopes


def _shareable_audience(audience: str) -> str:
    """``audience`` for a place more readers see than a flag's hidden column, such as a
    proposal's metadata: unsalted predicate digests are never written there, so one that
    holds any becomes the audience of what can't be told."""

    scopes = _recorded_scopes(audience)
    if scopes is None or any(_PREDICATE_DIGESTS in json.loads(scope) for scope in scopes):
        return knowledge_evidence_audience(None)
    return audience


def _checked_knowledge_evidence_audience(value: object) -> str:
    """``value`` when it is an audience :func:`knowledge_evidence_audience` would give;
    otherwise the audience of what can't be told, so a malformed or oversized one never
    stops a flag from being raised."""

    scopes = _recorded_scopes(value)
    return knowledge_evidence_audience(None) if scopes is None else _audience_of(scopes)


def _covers(reader: dict[str, Any], recorded: dict[str, Any]) -> bool:
    """Whether a reader of ``reader`` can read all that a read in ``recorded`` could, as
    far as can be shown field by field (both as ``_recorded_scope`` writes them): an entry
    must pass every field of a scope, so ``reader`` covers ``recorded`` when each of its
    fields admits all that ``recorded``'s does. Resource predicates are compared by
    digest: every one the reader is held to must hold the recorded read too."""

    if not reader.get("allow_all_namespaces") and (
        recorded.get("allow_all_namespaces")
        or not set(recorded.get("allowed_namespaces", ())) <= set(reader["allowed_namespaces"])
    ):
        return False
    required = recorded.get("required_labels", {})
    if any(required.get(key) != value for key, value in reader["required_labels"].items()):
        return False
    for field in ("allowed_source_types", "allowed_source_ids"):
        mine, theirs = reader.get(field), recorded.get(field)
        if mine is not None and (theirs is None or not set(theirs) <= set(mine)):
            return False
    return (
        set(recorded["allowed_visibilities"]) <= set(reader["allowed_visibilities"])
        and set(recorded["allowed_statuses"]) <= set(reader["allowed_statuses"])
        and (reader["include_expired"] or not recorded["include_expired"])
        and set(reader.get(_PREDICATE_DIGESTS, ())) <= set(recorded.get(_PREDICATE_DIGESTS, ()))
    )


def knowledge_evidence_shown(
    audience: str | None, reader: KnowledgeAccessScope | None, *, agent_owned: bool
) -> bool:
    """Whether evidence recorded for ``audience`` may be shown to a reader whose knowledge
    reads are made with ``reader`` (``None``: a reader whose scope can't be told): only
    when ``reader`` covers every scope the audience records. Evidence with no audience is
    shown, unless an agent's recheck owns it (``agent_owned``): it was found before
    audiences were recorded, so only a reader of all knowledge sees it."""

    if audience is None:
        if not agent_owned:
            return True
        audience = knowledge_evidence_audience(None)
    scopes = _recorded_scopes(audience)
    if reader is None or scopes is None:
        return False
    mine = json.loads(_recorded_scope(reader))
    return all(_covers(mine, json.loads(scope)) for scope in scopes)


def knowledge_flag_for_reader(
    flag: KnowledgeFlag, reader: KnowledgeAccessScope | None, agent_reasons: Collection[str]
) -> KnowledgeFlag:
    """``flag`` as a reader of ``reader`` is shown it: whole, or its title and reason
    without its text when its evidence isn't for that reader (``knowledge_evidence_shown``
    with ``knowledge_flag_audience``). ``agent_reasons`` are the reasons agents' rechecks
    own (``KnowledgeChecks.agent_reasons``)."""

    if flag.notice.text is None or knowledge_evidence_shown(
        knowledge_flag_audience(flag), reader, agent_owned=flag.reason in agent_reasons
    ):
        return flag
    return flag.model_copy(update={"notice": flag.notice.model_copy(update={"text": None})})


def knowledge_flag_audience(flag: KnowledgeFlag) -> str | None:
    """Who ``flag``'s text may be shown to (``knowledge_evidence_audience``): ``None`` when
    none was recorded, and the audience of what can't be told when the one recorded is for
    other text than the flag now has (``notice_text_audience``)."""

    audience = notice_text_audience(flag.notice)
    if audience == NOTICE_TEXT_AUDIENCE_UNKNOWN:
        return knowledge_evidence_audience(None)
    return audience


async def resolve_knowledge_flag(
    notices: NoticeWriter,
    ref: KnowledgeRevisionRef,
    reason: str,
    *,
    seen: KnowledgeFlag | None = None,
) -> KnowledgeFlag | None:
    """Resolve the flag, once the revision is no longer current or the cause is gone. With
    ``seen``, only while it is still the flag the caller judged; otherwise raises
    ``NoticeConflict`` (``NoticeStore.resolve_notice``)."""

    key = knowledge_flag_key(ref, reason)
    if seen is None:
        notice = await notices.resolve_notice(key)
    else:
        notice = await notices.resolve_notice(key, seen=seen.notice)
    return None if notice is None else KnowledgeFlag(ref=ref, reason=reason, notice=notice)


async def _listed(
    store: NoticeStore, prefix: str, statuses: tuple[NoticeStatus, ...]
) -> list[KnowledgeFlag]:
    found: list[KnowledgeFlag] = []
    # Notice keys sort by UTF-8 bytes in every store, and no key equals a prefix, so the
    # keys starting with it follow it in one run.
    after = prefix
    while True:
        page = await store.list_notices(statuses=statuses, after=after, limit=_PAGE)
        for notice in page:
            if not notice.key.startswith(prefix):
                return found
            flag = knowledge_flag(notice)
            if flag is not None:
                found.append(flag)
        if len(page) < _PAGE:
            return found
        after = page[-1].key


async def list_knowledge_flags(
    store: NoticeStore,
    *,
    entry_ids: list[str] | None = None,
    statuses: tuple[NoticeStatus, ...] = ("open",),
) -> list[KnowledgeFlag]:
    """Flags in ``statuses``, on any revision of ``entry_ids`` or on every entry.

    The default, ``open``, is what still needs a person; add ``acknowledged`` for the flags
    people confirmed. To read the flags on the revisions you are about to show, use
    :func:`current_knowledge_flags`.
    """

    if entry_ids is None:
        return await _listed(store, KNOWLEDGE_FLAG_KEY_PREFIX, statuses)
    found: list[KnowledgeFlag] = []
    for entry_id in dict.fromkeys(entry_ids):
        found.extend(await _listed(store, _entry_prefix(entry_id), statuses))
    return found


async def current_knowledge_flags(
    store: NoticeStore,
    refs: list[KnowledgeRevisionRef],
    *,
    statuses: tuple[NoticeStatus, ...] = ("open",),
) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]]:
    """The flags on exactly these revisions, by revision. Revisions with none are left out.

    Each revision's flags share one key prefix, so the stores Cayu ships read them for up
    to ``MAX_NOTICE_KEY_PREFIXES`` revisions in one query per page.
    """

    wanted = list(dict.fromkeys(refs))
    found: dict[KnowledgeRevisionRef, list[KnowledgeFlag]] = {}
    for start in range(0, len(wanted), MAX_NOTICE_KEY_PREFIXES):
        part = wanted[start : start + MAX_NOTICE_KEY_PREFIXES]
        asked = set(part)
        prefixes = [f"{_entry_prefix(ref.entry_id)}{ref.revision}:" for ref in part]
        after: str | None = None
        while True:
            page = await store.list_notices_with_prefixes(
                prefixes, statuses=statuses, after=after, limit=_PAGE
            )
            for notice in page:
                flag = knowledge_flag(notice)
                if flag is not None and flag.ref in asked:
                    found.setdefault(flag.ref, []).append(flag)
            if len(page) < _PAGE:
                break
            after = page[-1].key
    return found


__all__ = [
    "KNOWLEDGE_FLAG_KEY_PREFIX",
    "KNOWLEDGE_FLAG_REASON_MAX_CHARS",
    "KnowledgeFlag",
    "NoticeWriter",
    "current_knowledge_flags",
    "knowledge_evidence_audience",
    "knowledge_evidence_shown",
    "knowledge_flag",
    "knowledge_flag_audience",
    "knowledge_flag_for_reader",
    "knowledge_flag_key",
    "knowledge_flag_reason",
    "list_knowledge_flags",
    "parse_knowledge_flag_key",
    "raise_knowledge_flag",
    "resolve_knowledge_flag",
]
