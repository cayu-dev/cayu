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
the reason, and the store the entry is in (``store_id``, the identity
``KnowledgeStore.read_store_identity`` gives), so it needs no storage of its own and shows wherever notices do: the inbox,
``cayu inbox``, and the human-attention handoff. The answers are the notice's:

- the person keeps the entry as it is by acknowledging the flag (``cayu inbox
  acknowledge``). Raising the same flag again then keeps it acknowledged, so a confirmed
  revision isn't flagged again for the same reason;
- editing the entry publishes a new revision, and retiring it archives the revision. Either
  way the flag is about a revision that is no longer current, and whoever raised it resolves
  it (``resolve_knowledge_flag``; ``KnowledgeMaintenancePass`` does this for its own
  producers).

The notice store keeps each flag, with who acknowledged it and their reason, so an
application needs no table of stale entries or of the notes on them. Read them with
:func:`list_knowledge_flags` or, for exact revisions, :func:`current_knowledge_flags`. The
limit is a notice's: raising a resolved flag again opens a new occurrence, and the one
before it stays readable (``NoticeStore.list_earlier_notices``).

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
    NOTICE_STATUSES,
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
_KEY = re.compile(
    r"knowledge-flag:([^@:]+)@([1-9][0-9]*):([a-z0-9][a-z0-9_.-]*)(?:/([0-9a-f]{32}))?\Z"
)
_STORE_ID = re.compile(r"[0-9a-f]{32}")


class KnowledgeFlag(BaseModel):
    """One flag: the revision it is about, why, and the notice that carries it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ref: KnowledgeRevisionRef
    reason: str
    notice: Notice
    #: The store the entry is in, or ``None`` for a flag raised without one (before flags
    #: named their store, or on a store with no identity): it matches the entry and
    #: revision in any store.
    store_id: str | None = None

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


class UnrecordedKnowledgeFlag(KnowledgeFlag):
    """A flag for a wrong verdict that no notice store holds: there is none, or it couldn't
    be written. No store can say later that it was closed."""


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
        reopen_if_changed: bool = False,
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


def knowledge_flag_key(ref: KnowledgeRevisionRef, reason: str, store_id: str | None = None) -> str:
    """The notice key of the flag on ``ref`` in the store ``store_id`` names, for ``reason``.

    Without ``store_id`` the key names no store, as keys did before flags named theirs.
    """

    key = f"{_entry_prefix(ref.entry_id)}{ref.revision}:{knowledge_flag_reason(reason)}"
    if store_id is None:
        return key
    if type(store_id) is not str or _STORE_ID.fullmatch(store_id) is None:
        raise ValueError("store_id must be 32 lowercase hex digits.")
    return f"{key}/{store_id}"


def parse_knowledge_flag_key(key: str) -> tuple[KnowledgeRevisionRef, str] | None:
    """The revision and reason a notice key flags, or ``None`` for any other notice."""

    parsed = _parsed_key(key)
    return None if parsed is None else parsed[:2]


def knowledge_flag_store_id(key: str) -> str | None:
    """The store a flag's notice key names, or ``None`` when it names none."""

    parsed = _parsed_key(key)
    return None if parsed is None else parsed[2]


def _parsed_key(key: str) -> tuple[KnowledgeRevisionRef, str, str | None] | None:
    match = _KEY.match(key)
    if match is None:
        return None
    entry_id, revision, reason, store_id = match.groups()
    try:
        ref = KnowledgeRevisionRef(entry_id=_entry_id(entry_id), revision=int(revision))
    except ValueError:
        # Not a key this module wrote, such as a malformed entry part.
        return None
    return ref, reason, store_id


def knowledge_flag(notice: Notice) -> KnowledgeFlag | None:
    """The flag a notice carries, or ``None`` when it is some other notice."""

    parsed = _parsed_key(notice.key)
    if parsed is None:
        return None
    ref, reason, store_id = parsed
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice, store_id=store_id)


def _in_store(flag: KnowledgeFlag, store_id: str | None) -> bool:
    """Whether ``flag`` can be about an entry of the store ``store_id`` names: it names that
    store or none. For a store with no identity, only a flag that names none is."""

    return flag.store_id is None or flag.store_id == store_id


async def raise_knowledge_flag(
    notices: NoticeWriter,
    ref: KnowledgeRevisionRef,
    reason: str,
    title: str,
    *,
    text: str | None = None,
    severity: NoticeSeverity = "warning",
    reopen: int | None = None,
    reopen_if_changed: bool = False,
    audience: str | None = None,
    store_id: str | None = None,
    reader: NoticeStore | None = None,
) -> KnowledgeFlag:
    """Flag ``ref`` for ``reason``. Idempotent: an open or acknowledged flag is updated.

    ``store_id`` names the store the entry is in (``knowledge_store_identity``), so a
    reader can tell this entry and revision apart from the same ones in another store. A
    flag on ``ref`` for ``reason`` raised before flags named their store, still open or
    acknowledged, keeps its key: it is updated, and a person's answer on it stands.

    ``reopen`` names an acknowledged occurrence to ask about again: while the flag is
    still that occurrence, it opens as a new one (``NoticeStore.raise_notice``). With
    ``reopen_if_changed=True``, raising over an acknowledged occurrence keeps it unchanged
    when the text as stored matches, and opens the next occurrence when it differs.
    ``audience`` (:func:`knowledge_evidence_audience`) says who the text may be shown to;
    it is written with the text every time, so raising again replaces both. ``reader``
    is the notice store to look in, when ``notices`` only writes (an application's writer
    reads through its ``notice_store``).
    """

    key = knowledge_flag_key(ref, reason, store_id)
    if (
        store_id is not None
        and await _standing(reader or notices, knowledge_flag_key(ref, reason)) is not None
    ):
        store_id = None
        key = knowledge_flag_key(ref, reason)
    more: dict[str, Any] = {}
    if reopen_if_changed is not False:
        more["reopen_if_changed"] = reopen_if_changed
    if audience is not None:
        more["text_audience"] = audience
    notice = await notices.raise_notice(
        key,
        title,
        text=text,
        severity=severity,
        reopen=reopen,
        **more,
    )
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice, store_id=store_id)


async def _standing(notices: Any, key: str) -> Notice | None:
    """The open or acknowledged notice under ``key``, read through ``notices`` or the notice
    store it raises into (an application's); ``None`` when there is none or no way to read."""

    get = getattr(notices, "get_notice", None)
    if not callable(get):
        get = getattr(getattr(notices, "notice_store", None), "get_notice", None)
    if not callable(get):
        return None
    notice = await get(key)
    return notice if notice is not None and notice.status != "resolved" else None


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
    store_id: str | None = None,
    reader: NoticeStore | None = None,
) -> KnowledgeFlag | None:
    """Resolve the flag, once the revision is no longer current or the cause is gone. With
    ``seen``, only while it is still the flag the caller judged; otherwise raises
    ``NoticeConflict`` (``NoticeStore.resolve_notice``). ``store_id`` names the store, as
    for :func:`raise_knowledge_flag`; with ``seen``, it is the store ``seen`` names."""

    if seen is not None:
        store_id = seen.store_id
    elif store_id is not None:
        look = reader or notices
        named = await _standing(look, knowledge_flag_key(ref, reason, store_id))
        if named is None and await _standing(look, knowledge_flag_key(ref, reason)) is not None:
            # Raised before flags named their store, so it keeps the key without one.
            store_id = None
    key = knowledge_flag_key(ref, reason, store_id)
    if seen is None:
        notice = await notices.resolve_notice(key)
    else:
        notice = await notices.resolve_notice(key, seen=seen.notice)
    if notice is None:
        return None
    return KnowledgeFlag(ref=ref, reason=reason, notice=notice, store_id=store_id)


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
    """Flags in ``statuses``, on any revision of ``entry_ids`` or on every entry, in every
    store. One store's flags are :meth:`StoreFlags.listed`.

    The default, ``open``, is what still needs a person; add ``acknowledged`` for the flags
    people confirmed. To read the flags on the revisions you are about to show, use
    :func:`current_knowledge_flags`.
    """

    if entry_ids is None:
        listed = await _listed(store, KNOWLEDGE_FLAG_KEY_PREFIX, statuses)
    else:
        listed = []
        for entry_id in dict.fromkeys(entry_ids):
            listed.extend(await _listed(store, _entry_prefix(entry_id), statuses))
    return listed


async def current_knowledge_flags(
    store: NoticeStore,
    refs: list[KnowledgeRevisionRef],
    *,
    statuses: tuple[NoticeStatus, ...] = ("open",),
) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]]:
    """The flags on exactly these revisions, by revision, in every store. Revisions with
    none are left out. One store's flags are :meth:`StoreFlags.current`.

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


class StoreFlags:
    """One knowledge store's flags in a notice store: what every reader and writer of a
    store's flags goes through, so none can forget the store.

    Reads return the flags that name this store, and those that name none (raised before
    flags named their store); raises and resolves name it, and keep the key of an unnamed
    flag that is still open or acknowledged, so a person's answer on it stands. A store
    with no identity sees only unnamed flags, and raises them. Build one with :meth:`of`,
    which raises when the store has an identity it can't give now: reading every store's
    flags in its place could settle another store's.
    """

    def __init__(
        self,
        notices: NoticeStore,
        store_id: str | None,
        *,
        writer: NoticeWriter | None = None,
    ) -> None:
        if store_id is not None and (
            type(store_id) is not str or not _STORE_ID.fullmatch(store_id)
        ):
            raise ValueError("store_id must be 32 lowercase hex digits.")
        self.notices = notices
        self.store_id = store_id
        self.writer: NoticeWriter = notices if writer is None else writer

    @classmethod
    async def of(
        cls, notices: NoticeStore, store: object, *, writer: NoticeWriter | None = None
    ) -> StoreFlags:
        """The flags of ``store`` (a knowledge store, or a reader that says what it wraps)."""

        from cayu.knowledge.usage import knowledge_reader_store_id

        return cls(notices, await knowledge_reader_store_id(store, strict=True), writer=writer)

    def owns(self, flag: KnowledgeFlag) -> bool:
        """Whether ``flag`` can be about this store's entry: it names this store or none."""

        return _in_store(flag, self.store_id)

    async def current(
        self, refs: list[KnowledgeRevisionRef], *, statuses: tuple[NoticeStatus, ...] = ("open",)
    ) -> dict[KnowledgeRevisionRef, list[KnowledgeFlag]]:
        found = await current_knowledge_flags(self.notices, refs, statuses=statuses)
        kept = {ref: [flag for flag in flags if self.owns(flag)] for ref, flags in found.items()}
        return {ref: flags for ref, flags in kept.items() if flags}

    async def listed(
        self,
        *,
        entry_ids: list[str] | None = None,
        statuses: tuple[NoticeStatus, ...] = ("open",),
    ) -> list[KnowledgeFlag]:
        listed = await list_knowledge_flags(self.notices, entry_ids=entry_ids, statuses=statuses)
        return [flag for flag in listed if self.owns(flag)]

    async def erase(self, entry_id: str) -> int:
        """Erase every flag about the entry, settled ones too, and say how many there were."""

        found = await self.listed(entry_ids=[entry_id], statuses=NOTICE_STATUSES)
        return sum([await self.notices.delete_notice(flag.notice.key) for flag in found])

    async def notices_for(self, ref: KnowledgeRevisionRef, reason: str) -> list[Notice]:
        """The notices for ``ref`` and ``reason`` under the unnamed key and this store's,
        whatever their status, unnamed first."""

        found, failed = await self.notices_found(ref, reason)
        if failed is not None:
            raise failed
        return found

    async def notices_found(
        self, ref: KnowledgeRevisionRef, reason: str
    ) -> tuple[list[Notice], Exception | None]:
        """:meth:`notices_for` as far as the notices could be read, and why one couldn't."""

        keys = dict.fromkeys(
            (knowledge_flag_key(ref, reason), knowledge_flag_key(ref, reason, self.store_id))
        )
        found: list[Notice] = []
        failed: Exception | None = None
        for key in keys:
            try:
                notice = await self.notices.get_notice(key)
            except Exception as error:
                failed = failed or error
            else:
                found += [] if notice is None else [notice]
        return found, failed

    async def raise_flag(
        self,
        ref: KnowledgeRevisionRef,
        reason: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
        reopen: int | None = None,
        reopen_if_changed: bool = False,
        audience: str | None = None,
    ) -> KnowledgeFlag:
        return await raise_knowledge_flag(
            self.writer,
            ref,
            reason,
            title,
            text=text,
            severity=severity,
            reopen=reopen,
            reopen_if_changed=reopen_if_changed,
            audience=audience,
            store_id=self.store_id,
            reader=self.notices,
        )

    async def resolve(
        self, ref: KnowledgeRevisionRef, reason: str, *, seen: KnowledgeFlag | None = None
    ) -> KnowledgeFlag | None:
        if seen is not None and not self.owns(seen):
            raise ValueError("That flag is about another store's entry.")
        return await resolve_knowledge_flag(
            self.writer, ref, reason, seen=seen, store_id=self.store_id, reader=self.notices
        )


__all__ = [
    "KNOWLEDGE_FLAG_KEY_PREFIX",
    "KNOWLEDGE_FLAG_REASON_MAX_CHARS",
    "KnowledgeFlag",
    "NoticeWriter",
    "StoreFlags",
    "current_knowledge_flags",
    "knowledge_evidence_audience",
    "knowledge_evidence_shown",
    "knowledge_flag",
    "knowledge_flag_audience",
    "knowledge_flag_for_reader",
    "knowledge_flag_key",
    "knowledge_flag_reason",
    "knowledge_flag_store_id",
    "list_knowledge_flags",
    "parse_knowledge_flag_key",
    "raise_knowledge_flag",
    "resolve_knowledge_flag",
]
