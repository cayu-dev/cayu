"""Register a Release's tools and knowledge with Cayu Cloud and report their use.

This is the Runtime side of Cloud's ``cayu.agent-registry/v1`` contract. The outbound
credential is used only for this Agent's registry routes. Only allowlisted declarations
cross this boundary: no prompt, argument schema, argument, result, provider option,
metadata value, knowledge text or conversation-derived knowledge. The registration also
carries the Release's managed settings schema: the settings its parts declared, with the
code's values as defaults (``docs/managed-settings.md``).

A model's note is sent only when its current revision's activation receipt is a person's
review approval, or a person's keep of a proposed correction published that revision
with the text the keep approved (``_reviewed_model_revisions``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from cayu._knowledge_tool_supply import application_knowledge_sources
from cayu._version import __version__
from cayu.cloud_reporting import _store_identity
from cayu.events import EventType
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDisposition,
    KnowledgeActivationSource,
)
from cayu.knowledge.records import KnowledgeActorType, KnowledgeStatus, KnowledgeVisibility
from cayu.knowledge.search import KnowledgeListQuery, encode_knowledge_list_cursor
from cayu.knowledge.usage import knowledge_usage_contribution
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.tool_inventory import (
    APPROVALS as _APPROVALS,
)
from cayu.tool_inventory import (
    EFFECTS as _EFFECTS,
)
from cayu.tool_inventory import (
    TOOL_USAGE_EVENT_TYPES,
    ToolSourceMetadata,
    classify_tool_source,
    tool_usage_contribution,
)
from cayu.tool_inventory import (
    ToolApproval as _Approval,
)
from cayu.tool_inventory import (
    ToolEffect as _Effect,
)
from cayu.tool_inventory import (
    ToolSource as CloudToolSource,
)
from cayu.vaults.redaction import SecretRedactor

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.knowledge.activation_contracts import KnowledgeActivationReceipt
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.records import KnowledgeEntry
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.knowledge.search import KnowledgeListItem

_ModelT = TypeVar("_ModelT", bound=BaseModel)

logger = logging.getLogger(__name__)
CLOUD_REGISTRY_CONTRACT = "cayu.agent-registry/v1"
CLOUD_REGISTRY_TOKEN_ENV = "CAYU_CLOUD_REGISTRY_TOKEN"
# Cloud's limits (agent-registry-v1). Cloud refuses longer values instead of truncating
# them, so Runtime fits every value before sending it.
MAX_BODY_BYTES = 1024 * 1024
MAX_TOOLS = 500
MAX_KNOWLEDGE_ENTRIES = 500
MAX_AGENTS = 100
MAX_NAME = 128
MAX_ENTRY_ID_BYTES = 256
MAX_DESCRIPTION = 2_000
MAX_TITLE = 300
MAX_VERSION = 64
# Knowledge is listed a page at a time; a store with more shared entries than this is
# reported as truncated instead of being scanned to its end.
_KNOWLEDGE_PAGE = 100
_MAX_KNOWLEDGE_SCANNED = 10_000
_USAGE_PAGE = 100
_MAX_RESPONSE_BYTES = 64 * 1024
_RETRY_SECONDS = 30.0
# Knowledge everyone using the Agent shares. Per-user, per-session and per-task entries
# hold one person's or one conversation's knowledge and never leave the Runtime.
_SHARED_VISIBILITIES = (
    KnowledgeVisibility.GLOBAL,
    KnowledgeVisibility.ORGANIZATION,
    KnowledgeVisibility.PROJECT,
    KnowledgeVisibility.WORKSPACE,
)
# Application-authored entries that Cayu's curator or maintenance pipeline wrote from
# conversation evidence or a model's proposal carry these metadata keys.
_DERIVED_KNOWLEDGE_METADATA_KEYS = frozenset({"cayu_curator", "cayu_knowledge_maintenance"})
_USAGE_EVENT_TYPES = (*TOOL_USAGE_EVENT_TYPES, EventType.KNOWLEDGE_LOOKUP)
# Cloud allows newlines and tabs in descriptions and titles, never other control characters.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_LINE_BREAKS = re.compile(r"[\x00-\x1f\x7f]")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class CloudTool(_Model):
    name: str
    description: str | None = None
    agents: tuple[str, ...]
    source: CloudToolSource
    effect: _Effect
    approval: _Approval


#: The kinds of actor Cloud names an entry's author by; never who the author is.
CloudKnowledgeCreator = Literal["app", "user", "model", "system"]
_CLOUD_CREATORS: frozenset[str] = frozenset(get_args(CloudKnowledgeCreator))


class CloudKnowledgeEntry(_Model):
    id: str
    title: str | None = None
    kind: str
    # Only active entries are ever reported, whichever kind of actor created them.
    status: Literal["active"] = "active"
    created_by: CloudKnowledgeCreator
    updated_at: datetime


class CloudKnowledge(_Model):
    available: bool
    truncated: bool
    entries: tuple[CloudKnowledgeEntry, ...] = ()


class CloudRuntime(_Model):
    version: str = __version__


#: The optional parts of a registration, newest first.
_OPTIONAL_PARTS = ("connection_slots", "model_slots", "settings_schema")
#: The optional parts of a registration Cloud refuses by name, and what each refusal names.
_REFUSED_PARTS = {
    "connection_slots_invalid": "connection_slots",
    "model_slots_invalid": "model_slots",
    "settings_schema_invalid": "settings_schema",
}
#: How a Cloud from before connection slots' events, or their settings, refuses a slot that
#: carries them. The path ends at the slot, so a key inside its settings never matches.
_SLOT_FIELD_UNKNOWN = re.compile(
    r"`connection_slots\[\d+\]` has an unknown field `(events|settings)`"
)
#: The field a Cloud that reads slots' settings names when it refuses some.
_SLOT_SETTINGS_FIELD = re.compile(r"connection_slots\[\d+\]\.settings(?:[.\[].*)?", re.DOTALL)


class CloudRegistration(_Model):
    contract: str = CLOUD_REGISTRY_CONTRACT
    runtime: CloudRuntime = Field(default_factory=CloudRuntime)
    # The session store's identity: Cloud's cursor counts this store's sequence.
    store_id: str | None = None
    start_cursor: int | None = Field(default=None, ge=0)
    # A cursor Cloud answered that this store can't reach (its newest event is below it).
    replaces_cursor: int | None = Field(default=None, ge=0)
    agents: tuple[str, ...]
    tools: tuple[CloudTool, ...]
    knowledge: CloudKnowledge
    # The Release's cayu.managed-settings-schema/v1 document (docs/managed-settings.md).
    # A plain mapping, so that encoding keeps each setting's null default.
    settings_schema: dict[str, Any] | None = None
    # The Release's model slots, [{"name", "default", "label"?}]; left out when it declares none.
    model_slots: list[dict[str, Any]] | None = None
    # The Release's connection slots, [{"name", "connectors", "scopes", "description"?,
    # "events"?}]; left out when it declares none.
    # A slot given settings for its connector carries them as "settings".
    connection_slots: list[dict[str, Any]] | None = None


class CloudToolUsage(_Model):
    name: str
    calls: int = 0
    failures: int = 0
    approved: int = 0
    rejected: int = 0
    last_used_at: datetime | None = None


class CloudKnowledgeUsage(_Model):
    id: str
    lookups: int = 0
    last_used_at: datetime | None = None


class CloudUsageReport(_Model):
    contract: str = CLOUD_REGISTRY_CONTRACT
    store_id: str | None = None
    after: int | None = Field(ge=0)
    through: int = Field(ge=1)
    tools: tuple[CloudToolUsage, ...] = ()
    knowledge: tuple[CloudKnowledgeUsage, ...] = ()


def _encode(value: BaseModel) -> bytes:
    return json.dumps(
        value.model_dump(mode="json", exclude_none=True), separators=(",", ":")
    ).encode()


def _same_signal(
    left: tuple[list[tuple[KnowledgeStore, Any]], tuple[int | None, ...]],
    right: tuple[list[tuple[KnowledgeStore, Any]], tuple[int | None, ...]] | None,
) -> bool:
    """Whether two knowledge signals match: the same stores, told apart as registration
    tells them apart (the store itself and the scope it is read under), and the same
    sequences. The publisher holds the stores it compares, so none can be freed."""
    if right is None:
        return False
    (sources, sequences), (other_sources, other_sequences) = left, right
    return (
        sequences == other_sequences
        and len(sources) == len(other_sources)
        and all(
            store is other and scope == other_scope
            for (store, scope), (other, other_scope) in zip(sources, other_sources, strict=True)
        )
    )


def _declared(registration: CloudRegistration) -> bytes:
    """What a registration declares, without where its store's use is counted from.

    Two registrations from one process (one Release) that declare the same are the same:
    the cursor fields move with every report and never change what Cloud shows.
    """
    return hashlib.sha256(
        _encode(registration.model_copy(update={"start_cursor": None, "replaces_cursor": None}))
    ).digest()


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def _text(value: str | None, limit: int) -> str | None:
    """Fit free text to Cloud's rules, or None when nothing printable is left."""
    if value is None:
        return None
    cleaned = _CONTROL.sub(" ", value).strip()[:limit].strip()
    return cleaned or None


def _line(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    cleaned = _LINE_BREAKS.sub(" ", value).strip()
    return cleaned if cleaned and len(cleaned) <= limit else None


@dataclass(frozen=True)
class _Registered:
    """What one registration declared, so use is counted only for it."""

    tools: frozenset[str] = frozenset()
    # Knowledge lookups name (namespace, entry id); Cloud keys entries by id alone.
    knowledge: frozenset[tuple[str, str]] = frozenset()


async def _reviewed_model_revisions(
    store: KnowledgeStore,
    items: Sequence[KnowledgeListItem],
    scope: KnowledgeAccessScope | None,
) -> frozenset[tuple[str, int]]:
    """The page's model-written revisions a person's review approved, in one store read,
    and one more for each revision without a receipt of its own.

    Its activation receipt says so: a review approval that activated that exact revision.
    A revision with no receipt of its own counts only when a person's keep of a proposed
    correction published it (``_kept_correction_reviewed``). A store that keeps no
    receipts proves none.
    """
    models = [
        item.entry for item in items if item.entry.created_by_type is KnowledgeActorType.MODEL
    ]
    if not models:
        return frozenset()
    try:
        receipts = await store.load_entry_activation_receipts(
            [(entry.id, entry.revision) for entry in models], access_scope=scope
        )
    except NotImplementedError:
        return frozenset()
    reviewed: set[tuple[str, int]] = set()
    for entry in models:
        revision = (entry.id, entry.revision)
        receipt = receipts.get(revision)
        if (
            _review_approved(receipt)
            if receipt is not None
            else await _kept_correction_reviewed(store, entry, scope)
        ):
            reviewed.add(revision)
    return frozenset(reviewed)


def _review_approved(receipt: KnowledgeActivationReceipt) -> bool:
    return (
        receipt.authority.request.source is KnowledgeActivationSource.REVIEW_APPROVAL
        and receipt.authority.decision.disposition is KnowledgeActivationDisposition.ACTIVATE
    )


async def _kept_correction_reviewed(
    store: KnowledgeStore, entry: KnowledgeEntry, scope: KnowledgeAccessScope | None
) -> bool:
    """Whether a person's keep of a proposed correction published ``entry``'s revision.

    The keep publishes the proposal's text as the next revision of the entry it corrects
    and records the keep's operation there (``KnowledgeReviewWorkflow.approve``); the
    review approval's receipt is the proposal's, by that operation. It counts only when
    that receipt is a review approval of a correction of the revision just before this
    one, by the person the revision names as its editor, with this revision's title, kind
    and text, so no text a person didn't approve is ever taken for approved. The proposal
    is archived once applied, so its receipt is read as a reviewer reads it.
    """

    from cayu.knowledge._flag_settlement import KNOWLEDGE_EDIT_METADATA_KEY
    from cayu.knowledge.corrections import knowledge_correction_target
    from cayu.knowledge.scopes import knowledge_review_scope

    edit = entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    kept = edit.get("correction") if isinstance(edit, dict) else None
    # A later revision carries the record over, naming the revision before the keep.
    if (
        not isinstance(edit, dict)
        or not isinstance(kept, dict)
        or edit.get("previous_revision") != entry.revision - 1
        or type(kept.get("operation_id")) is not str
    ):
        return False
    try:
        receipt = await store.load_activation_receipt(
            kept["operation_id"],
            access_scope=None if scope is None else knowledge_review_scope(scope),
        )
    except (NotImplementedError, PermissionError, ValueError):
        return False
    if receipt is None or not _review_approved(receipt) or receipt.entry_id != kept.get("entry_id"):
        return False
    proposal = receipt.authority.request.candidate_entry
    target = knowledge_correction_target(proposal)
    return (
        target is not None
        and (target[0].entry_id, target[0].revision) == (entry.id, entry.revision - 1)
        and receipt.authority.decision.policy_identity == edit.get("edited_by")
        and (proposal.title, proposal.kind, proposal.text) == (entry.title, entry.kind, entry.text)
    )


@dataclass(frozen=True)
class _ListedKnowledge:
    """What one knowledge listing found, and the earliest expiry among what it reported."""

    knowledge: CloudKnowledge
    # Each reported entry id's namespace.
    namespaces: dict[str, str]
    expires_at: datetime | None = None


async def _registered_knowledge(
    app: CayuApp,
    sanitize: Callable[[str | None], str | None],
) -> _ListedKnowledge:
    available = False
    truncated = False
    scanned = 0
    entries: list[CloudKnowledgeEntry] = []
    namespaces: dict[str, str] = {}
    expires_at: datetime | None = None
    now = datetime.now(UTC)
    for store, scope in application_knowledge_sources(app, include_factories=False):
        available = True
        cursor = None
        while not truncated:
            result = await store.list_entries(
                KnowledgeListQuery(
                    cursor=cursor,
                    limit=_KNOWLEDGE_PAGE,
                    max_bytes=MAX_BODY_BYTES,
                    statuses=[KnowledgeStatus.ACTIVE],
                    visibilities=list(_SHARED_VISIBILITIES),
                    include_expired=False,
                ),
                access_scope=scope,
            )
            reviewed = await _reviewed_model_revisions(store, result.entries, scope)
            for item in result.entries:
                entry = item.entry
                scanned += 1
                # Active shared entries, whichever kind of actor created them: never a
                # pending proposal, or knowledge Cayu derived from conversations. Cloud
                # keys entries by id alone, so an id already reported is not sent again.
                if (
                    entry.created_by_type.value not in _CLOUD_CREATORS
                    # A model's note only once a person's review approved this revision:
                    # under automatic governance a note is active with no one approving it.
                    or (
                        entry.created_by_type is KnowledgeActorType.MODEL
                        and (entry.id, entry.revision) not in reviewed
                    )
                    or entry.status is not KnowledgeStatus.ACTIVE
                    or entry.visibility not in _SHARED_VISIBILITIES
                    or (entry.expires_at is not None and _aware(entry.expires_at) <= now)
                    or _DERIVED_KNOWLEDGE_METADATA_KEYS.intersection(entry.metadata)
                    or entry.id in namespaces
                    or sanitize(entry.id) != entry.id
                    or len(entry.id.encode()) > MAX_ENTRY_ID_BYTES
                    or _LINE_BREAKS.search(entry.id)
                ):
                    continue
                kind = _line(sanitize(entry.kind), MAX_NAME)
                if kind is None:
                    continue
                if len(entries) == MAX_KNOWLEDGE_ENTRIES:
                    truncated = True
                    break
                namespaces[entry.id] = entry.namespace
                if entry.expires_at is not None:
                    expiry = _aware(entry.expires_at)
                    expires_at = expiry if expires_at is None else min(expires_at, expiry)
                entries.append(
                    CloudKnowledgeEntry(
                        id=entry.id,
                        title=entry.title,
                        kind=kind,
                        created_by=entry.created_by_type.value,
                        updated_at=_aware(entry.updated_at),
                    )
                )
            if truncated or not result.truncated:
                break
            if scanned >= _MAX_KNOWLEDGE_SCANNED:
                truncated = True
                break
            if not result.entries:
                raise ValueError("Knowledge registration cannot advance its bounded page.")
            next_cursor = encode_knowledge_list_cursor(result.entries[-1].entry)
            if next_cursor == cursor:
                raise ValueError("Knowledge registration cursor did not advance.")
            cursor = next_cursor
    knowledge = CloudKnowledge(available=available, truncated=truncated, entries=tuple(entries))
    return _ListedKnowledge(knowledge, namespaces, expires_at)


def _sanitizer(
    app: CayuApp, transport_redactor: SecretRedactor | None
) -> Callable[[str | None], str | None]:
    def sanitize(value: str | None) -> str | None:
        if value is None:
            return None
        redacted = app.redact_json(value)
        assert isinstance(redacted, str)
        return transport_redactor.redact_text(redacted) if transport_redactor else redacted

    return sanitize


async def _build_registration(
    app: CayuApp,
    *,
    project_root: Path | None,
    start_cursor: int | None,
    transport_redactor: SecretRedactor | None = None,
    store_id: str | None = None,
    replaces_cursor: int | None = None,
    settings_schema: bool = True,
    model_slots: bool = True,
    connection_slots: bool = True,
    connection_slot_events: bool = True,
    connection_slot_settings: bool = True,
    listed: _ListedKnowledge | None = None,
) -> tuple[CloudRegistration, _Registered]:
    """Build the registration; ``listed`` reuses a knowledge listing instead of reading.
    Without ``connection_slot_events``, the connection slots leave out their events.
    Without ``connection_slot_settings``, the slots that have settings are left out whole: a
    slot sent without its settings could mean something else to its connector."""
    from cayu.mcp.tools import McpToolAdapter
    from cayu.runtime.manifest import describe_inventory_tools

    sanitize = _sanitizer(app, transport_redactor)

    source_metadata = ToolSourceMetadata()
    declarations = describe_inventory_tools(app, project_root=project_root)
    agents: list[str] = []
    tools: dict[str, CloudTool] = {}
    registrations = sorted(app._agent_registry.registrations.items())
    for agent_name, registration in registrations:
        name = _line(sanitize(agent_name), MAX_NAME)
        if name is None or len(agents) == MAX_AGENTS:
            continue
        agents.append(name)
        declared: list[tuple[str, CloudTool]] = []
        for tool, (tool_name, registered) in zip(
            declarations[agent_name], sorted(registration.tools.items()), strict=True
        ):
            description = (
                registered.tool.definition.description
                if isinstance(registered.tool, McpToolAdapter)
                else registered.description
            )
            declared.append(
                (
                    tool_name,
                    CloudTool(
                        name=tool_name,
                        description=description,
                        agents=(name,),
                        source=classify_tool_source(
                            tool,
                            registered.tool,
                            sanitize,
                            source_metadata=source_metadata,
                            name_limit=MAX_NAME,
                            version_limit=MAX_VERSION,
                        ),
                        effect=_EFFECTS.get(tool.effect, "external"),
                        approval=_APPROVALS.get(tool.policy_coverage, "unknown"),
                    ),
                )
            )
        for hosted in registration.hosted_tools:
            declared.append(
                (
                    hosted.type,
                    CloudTool(
                        name=hosted.type,
                        description="Model-provider hosted tool",
                        agents=(name,),
                        source=CloudToolSource(
                            kind="provider", provider=hosted.type.partition("_")[0]
                        ),
                        effect="none",
                        # Cayu never asks a person before a provider-hosted call.
                        approval="never",
                    ),
                )
            )
        for tool_name, tool in declared:
            if _line(sanitize(tool_name), MAX_NAME) != tool_name:
                continue
            existing = tools.get(tool_name)
            if existing is not None:
                tools[tool_name] = existing.model_copy(
                    update={
                        "agents": tuple(dict.fromkeys((*existing.agents, name))),
                        "approval": existing.approval
                        if existing.approval == tool.approval
                        else "unknown",
                        "effect": max(
                            (existing.effect, tool.effect),
                            key={"none": 0, "idempotent": 1, "external": 2}.__getitem__,
                        ),
                        "source": existing.source
                        if existing.source == tool.source
                        else CloudToolSource(kind="unknown"),
                        "description": existing.description
                        if existing.description == tool.description
                        else None,
                    }
                )
            elif len(tools) < MAX_TOOLS:
                tools[tool_name] = tool
    if listed is None:
        listed = await _registered_knowledge(app, sanitize)
    knowledge, namespaces = listed.knowledge, listed.namespaces
    registration_value = _redact(
        app,
        CloudRegistration(
            store_id=store_id,
            start_cursor=start_cursor,
            replaces_cursor=replaces_cursor,
            agents=tuple(agents),
            tools=tuple(tools.values()),
            knowledge=knowledge,
        ),
    )
    if transport_redactor is not None:
        registration_value = CloudRegistration.model_validate(
            transport_redactor.redact_json(registration_value.model_dump(mode="json"))
        )
    if settings_schema:
        # Added after redaction so that Cloud's recomputed digest matches; declaring a
        # setting already refuses one that contains a secret.
        registration_value = registration_value.model_copy(
            update={"settings_schema": app.managed_settings_schema()}
        )
    try:
        declared_slots = app.model_slots() if model_slots else ()
    except ValueError:
        # Startup refuses undeclared slots; registration never fails because of them.
        declared_slots = ()
    if declared_slots:
        # Added after redaction, like the settings schema: declaring a slot refuses a secret.
        registration_value = registration_value.model_copy(
            update={"model_slots": [slot.declaration() for slot in declared_slots]}
        )
    declared_connections = app.connection_slots() if connection_slots else ()
    if not connection_slot_settings:
        declared_connections = tuple(slot for slot in declared_connections if slot.settings is None)
    if declared_connections:
        # Added after redaction too: declaring a connection slot refuses a secret.
        registration_value = registration_value.model_copy(
            update={
                "connection_slots": [
                    slot.declaration()
                    if connection_slot_events
                    else slot.model_copy(update={"events": ()}).declaration()
                    for slot in declared_connections
                ]
            }
        )
    registration_value = _fit_registration(registration_value)
    return registration_value, _Registered(
        tools=frozenset(tool.name for tool in registration_value.tools),
        knowledge=frozenset(
            (namespaces[entry.id], entry.id)
            for entry in registration_value.knowledge.entries
            if entry.id in namespaces
        ),
    )


def _handled_slots(slots: list[dict[str, Any]] | None) -> list[str]:
    """The declared slots whose handlers take events, by name."""

    return sorted(slot["name"] for slot in slots or () if slot.get("events"))


def _slots_with_settings(slots: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The declared slots that carry settings for their connector."""

    return [slot for slot in slots or () if "settings" in slot]


def _unknown_slot_field(refusal: Mapping[str, Any]) -> str | None:
    """The field of a slot (its events or settings) that one of Cloud's refusals doesn't know."""

    message = refusal.get("message")
    if refusal.get("code") != "connection_slots_invalid" or not isinstance(message, str):
        return None
    unknown = _SLOT_FIELD_UNKNOWN.search(message)
    return None if unknown is None else unknown.group(1)


def _refuses_slot_settings(refusal: Mapping[str, Any]) -> bool:
    """Whether one of Cloud's refusals (code, message, field) is about slots' settings: the
    field is unknown to it, or it names a place in them."""

    if refusal.get("code") != "connection_slots_invalid":
        return False
    field = refusal.get("field")
    return _unknown_slot_field(refusal) == "settings" or (
        isinstance(field, str) and _SLOT_SETTINGS_FIELD.fullmatch(field) is not None
    )


def _unsent_events(slots: list[dict[str, Any]] | None) -> str:
    """What leaving out ``slots`` costs their handlers, for a warning: Cloud then sends no
    connector events to them."""

    handled = _handled_slots(slots)
    if not handled:
        return ""
    return f" or send connection events for {', '.join(handled)} (on_connection_event)"


def _fit_registration(registration: CloudRegistration) -> CloudRegistration:
    """Keep the body under Cloud's limit: drop the connection slots first, then knowledge
    entries, then shorten descriptions, never sending a body Cloud would refuse on every
    retry."""
    # Redaction can lengthen text, so the per-value limits apply again here.
    registration = registration.model_copy(
        update={
            "tools": tuple(
                tool.model_copy(update={"description": _text(tool.description, MAX_DESCRIPTION)})
                for tool in registration.tools
            ),
            "knowledge": registration.knowledge.model_copy(
                update={
                    "entries": tuple(
                        entry.model_copy(update={"title": _text(entry.title, MAX_TITLE)})
                        for entry in registration.knowledge.entries
                    )
                }
            ),
        }
    )
    if len(_encode(registration)) <= MAX_BODY_BYTES:
        return registration
    if registration.connection_slots is not None:
        # The declarations help people bind the slots and route connector events to the
        # handlers: they go before any inventory.
        logger.warning(
            "This Release's registration is over Cayu Cloud's limit; registering without its "
            "connection slots, so Cloud can't offer them when its slots are bound%s.",
            _unsent_events(registration.connection_slots),
        )
        registration = registration.model_copy(update={"connection_slots": None})
        if len(_encode(registration)) <= MAX_BODY_BYTES:
            return registration
    entries = registration.knowledge.entries
    while entries:
        entries = entries[: len(entries) // 2]
        candidate = registration.model_copy(
            update={
                "knowledge": registration.knowledge.model_copy(
                    update={"entries": entries, "truncated": True}
                )
            }
        )
        if len(_encode(candidate)) <= MAX_BODY_BYTES:
            return candidate
    registration = registration.model_copy(
        update={
            "knowledge": registration.knowledge.model_copy(
                update={"entries": (), "truncated": True}
            )
        }
    )
    limit = MAX_DESCRIPTION
    while len(_encode(registration)) > MAX_BODY_BYTES:
        limit //= 2
        registration = registration.model_copy(
            update={
                "tools": tuple(
                    tool.model_copy(
                        update={"description": _text(tool.description, limit) if limit else None}
                    )
                    for tool in registration.tools
                )
            }
        )
        if limit == 0:
            break
    # Associations can dominate the body even without descriptions: every tool
    # may belong to every specialist. Keep a deterministic prefix that fits;
    # _build_registration derives its usage allowlist from this final inventory.
    tools = registration.tools
    lower, upper = 0, len(tools)
    while lower < upper:
        count = (lower + upper + 1) // 2
        candidate = registration.model_copy(update={"tools": tools[:count]})
        if len(_encode(candidate)) <= MAX_BODY_BYTES:
            lower = count
        else:
            upper = count - 1
    return registration.model_copy(update={"tools": tools[:lower]})


async def cloud_registration(
    app: CayuApp, *, project_root: Path | None = None, start_cursor: int | None = None
) -> CloudRegistration:
    """Project public declarations; never export a whole app or knowledge record.

    Knowledge is limited to active, unexpired, shared entries, from the app's knowledge
    store, the stores it built with ``ApplicationStores.knowledge_store_for`` and its
    registered environments' stores; each is sent with the kind of actor that created it.
    A model-written entry is listed only when a person's review approved its current
    revision, never when automatic governance activated it. Pending proposals, per-user, per-session and per-task entries, and entries Cayu's
    curator or maintenance pipeline derived are never listed.
    Environment factories are not materialized for discovery.
    """
    registration, _ = await _build_registration(
        app, project_root=project_root, start_cursor=start_cursor
    )
    return registration


def _redact(app: CayuApp, value: _ModelT) -> _ModelT:
    return type(value).model_validate(app.redact_json(value.model_dump(mode="json")))


async def _session_store_identity(app: CayuApp) -> str | None:
    """The session store's identity, or None when it has none (a revision-124 database)."""
    try:
        return await _store_identity(app)
    except NotImplementedError:
        return None


async def newest_event_sequence(app: CayuApp) -> int:
    """The newest durable event sequence, where a starting process's use begins."""
    newest = await app.session_store.query_events(
        EventQuery(limit=1, order_by=EventOrder.SEQUENCE_DESC)
    )
    return newest[0].sequence if newest else 0


@dataclass
class _Totals:
    calls: int = 0
    failures: int = 0
    approved: int = 0
    rejected: int = 0
    lookups: int = 0
    last_used_at: datetime | None = None

    def used(self, at: datetime) -> None:
        at = _aware(at)
        if self.last_used_at is None or at > self.last_used_at:
            self.last_used_at = at


async def _cloud_usage_report(
    app: CayuApp,
    registered: _Registered,
    *,
    after: int | None,
    limit: int = _USAGE_PAGE,
    covered: int | None = None,
) -> tuple[CloudUsageReport | None, bool]:
    """Count the registered tools' and entries' use in the next events after ``after``.

    Counts are totals over ``(after, through]``, so the body is bounded by what was
    registered, never by how many events the window holds. With ``covered``, the window
    stops at that sequence: later events wait for a registration that covers them.
    """
    if covered is not None and covered <= (after or 0):
        return None, False
    events = await app.session_store.query_events(
        EventQuery(
            after_sequence=after or 0,
            before_sequence=None if covered is None else covered + 1,
            limit=limit,
            order_by=EventOrder.SEQUENCE_ASC,
            event_types=_USAGE_EVENT_TYPES,
        )
    )
    if not events:
        return None, False
    tools: dict[str, _Totals] = {}
    knowledge: dict[str, _Totals] = {}
    for record in events:
        event = record.event
        if event.type == EventType.KNOWLEDGE_LOOKUP:
            contribution = knowledge_usage_contribution(event)
            if contribution is None:
                continue
            namespace, ids = contribution
            for entry_id in ids:
                if (namespace, entry_id) in registered.knowledge:
                    totals = knowledge.setdefault(entry_id, _Totals())
                    totals.lookups += 1
                    totals.used(event.timestamp)
            continue
        contribution = tool_usage_contribution(event)
        if contribution is None or contribution.name not in registered.tools:
            continue
        totals = tools.setdefault(contribution.name, _Totals())
        totals.calls += contribution.calls
        totals.failures += contribution.failures
        totals.approved += contribution.approved
        totals.rejected += contribution.rejected
        if contribution.calls:
            totals.used(event.timestamp)
    report = CloudUsageReport(
        after=after,
        through=events[-1].sequence,
        tools=tuple(
            CloudToolUsage(
                name=name,
                calls=value.calls,
                failures=value.failures,
                approved=value.approved,
                rejected=value.rejected,
                last_used_at=value.last_used_at,
            )
            for name, value in tools.items()
        ),
        knowledge=tuple(
            CloudKnowledgeUsage(id=entry_id, lookups=value.lookups, last_used_at=value.last_used_at)
            for entry_id, value in knowledge.items()
        ),
    )
    return report, len(events) == limit


class CloudInventoryConfig(_Model):
    api_url: str
    application_id: str
    release_id: str
    token: SecretStr

    @model_validator(mode="after")
    def validate_destination(self) -> CloudInventoryConfig:
        try:
            parsed = urlsplit(self.api_url)
            valid_url = (
                parsed.scheme == "https"
                and parsed.hostname
                and not parsed.username
                and not parsed.password
                and not parsed.query
                and not parsed.fragment
            )
        except ValueError:
            valid_url = False
        token = self.token.get_secret_value()
        if (
            not valid_url
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", self.application_id)
            or not self.release_id
            or _LINE_BREAKS.search(self.release_id)
            or not token
            or any(ord(c) < 33 or ord(c) > 126 for c in token)
        ):
            raise ValueError(
                "Cloud registration requires an HTTPS API URL, application id, Release id "
                "and registry token."
            )
        return self

    @classmethod
    def from_environment(
        cls, *, release_id: str, environ: Mapping[str, str] | None = None
    ) -> CloudInventoryConfig | None:
        source = os.environ if environ is None else environ
        token = source.get(CLOUD_REGISTRY_TOKEN_ENV)
        if token is None:
            return None
        return cls(
            api_url=source.get("CAYU_CLOUD_API_URL", "").strip().rstrip("/"),
            application_id=source.get("CAYU_CLOUD_APPLICATION_ID", ""),
            release_id=release_id,
            token=SecretStr(token),
        )


class CloudRegistryRefused(Exception):
    """Cloud's definite refusal: its error code and detail, never a response body."""

    def __init__(
        self,
        status: int,
        code: str | None,
        detail: Mapping[str, Any],
        *,
        named_parts: frozenset[str] = frozenset(),
        slot_events_unknown: bool = False,
        slot_settings_refused: bool = False,
    ) -> None:
        super().__init__(f"Cayu Cloud refused the agent registry request ({status}).")
        self.status = status
        self.code = code
        self.detail = dict(detail)
        #: The optional registration parts Cloud's message names, as a Cloud from before one of
        #: them does when it refuses that unknown field.
        self.named_parts = named_parts
        #: Cloud refused the connection slots for carrying ``events``, as one from before
        #: them does.
        self.slot_events_unknown = slot_events_unknown
        #: Cloud refused the connection slots for their ``settings``: it doesn't know the
        #: field, or refused what one holds.
        self.slot_settings_refused = slot_settings_refused


class _ReporterStopped(Exception):
    pass


class CloudInventoryPublisher:
    """One lifecycle-owned publisher; network failures never stop agent work."""

    def __init__(
        self,
        app: CayuApp,
        config: CloudInventoryConfig,
        *,
        client: httpx.AsyncClient,
        project_root: Path | None = None,
    ) -> None:
        self._app = app
        self._config = config
        self._client = client
        self._project_root = project_root
        self._start_cursor: int | None = None
        self._registered: _Registered | None = None
        self._store_id: str | None = None
        # Where this store's use is counted to. Cloud keeps a cursor per session store, so it
        # is always in this store's sequence.
        self._cursor: int | None = None
        # The newest event sequence read before the knowledge signal of the last listing
        # Cloud accepted (or found unchanged). A lookup of an entry is appended after the
        # entry was written, so every event up to it names only knowledge that listing could
        # see, and reports stop there: a later lookup waits for the next check instead of being
        # counted against an allowlist that leaves its entry out.
        self._covered = 0
        # A replacement Cloud hasn't answered yet: the cursor replaced and the start sent, kept
        # so a retry doesn't move the start past events written in between.
        self._replacement: tuple[int, int] | None = None
        # Cloud refuses an invalid settings schema, model slots or connection slots with 422 and
        # keeps the rest of the registration; later registrations leave the refused part out.
        self._settings_schema_refused = False
        self._model_slots_refused = False
        self._connection_slots_refused = False
        # A Cloud from before connection slots' events refuses slots that carry them; later
        # registrations declare the slots without their events.
        self._connection_slot_events_refused = False
        # A Cloud that refuses slots' settings gets the slots without any; later registrations
        # leave out the slots that have settings.
        self._connection_slot_settings_refused = False
        # What the last registration Cloud accepted declared (``_declared``) and the use it
        # counts, so a pass registers again only when either has changed; None registers again.
        self._declared: tuple[bytes, _Registered] | None = None
        # Cloud answered that another Release counts this Agent's use. A Release that isn't
        # current doesn't register again for a change, so an older one still running in a
        # rollout never takes counting back or replaces what Cloud shows.
        self._not_current = False
        # The last pass found more to report at once, so this one follows it without a sleep.
        self._draining = False
        # The knowledge the last registration Cloud accepted listed, and the signal read just
        # before listing it (``_knowledge_signal``): while the signal holds and no listed entry
        # has expired, a pass reuses the listing instead of reading the knowledge again.
        self._listed: _ListedKnowledge | None = None
        self._signal: tuple[list[tuple[KnowledgeStore, Any]], tuple[int | None, ...]] | None = None

    def _route(self, suffix: str = "") -> str:
        return (
            f"{self._config.api_url}/v1/applications/"
            f"{quote(self._config.application_id, safe='')}/agent-registry/releases/"
            f"{quote(self._config.release_id, safe='')}{suffix}"
        )

    async def _send(self, method: str, url: str, value: BaseModel) -> dict[str, Any]:
        # The transport credential is not a workload secret, so redact it here too.
        redactor = SecretRedactor(self._config.token)
        sanitized = type(value).model_validate(redactor.redact_json(value.model_dump(mode="json")))
        body = _encode(sanitized)
        if len(body) > MAX_BODY_BYTES:
            raise ValueError("Cloud registry body exceeds its byte limit.")
        async with self._client.stream(
            method,
            url,
            content=body,
            headers={
                "Authorization": f"Bearer {self._config.token.get_secret_value()}",
                "Content-Type": "application/json",
            },
            follow_redirects=False,
        ) as response:
            raw = bytearray()
            async for chunk in response.aiter_bytes():
                raw.extend(chunk)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    break
        try:
            answer = json.loads(bytes(raw)) if len(raw) <= _MAX_RESPONSE_BYTES else {}
        except ValueError:
            answer = {}
        if not isinstance(answer, dict):
            answer = {}
        if response.is_success:
            return answer
        error = answer.get("error")
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        detail = error.get("detail")
        detail = detail if isinstance(detail, dict) else {}
        message = error.get("message")
        also = detail.get("also")
        refusals = [
            error,
            *(item for item in (also if isinstance(also, list) else []) if isinstance(item, dict)),
        ]
        raise CloudRegistryRefused(
            response.status_code,
            code if isinstance(code, str) else None,
            detail,
            named_parts=frozenset(
                part
                for part in _OPTIONAL_PARTS
                if isinstance(message, str) and f"`{part}`" in message
            ),
            slot_events_unknown=any(_unknown_slot_field(item) == "events" for item in refusals),
            # The first refusal names its field in ``detail``, the others in themselves.
            slot_settings_refused=any(
                _refuses_slot_settings(item)
                for item in ({**error, "field": detail.get("field")}, *refusals[1:])
            ),
        )

    @staticmethod
    def _cursor_from(value: object) -> int | None:
        return value if type(value) is int and value >= 0 else None

    async def register(
        self,
        *,
        start_cursor: int | None = None,
        replaces_cursor: int | None = None,
        if_changed: bool = False,
    ) -> None:
        """Register this Release and its session store, and follow the cursor Cloud answers.

        The start is where this store's use is counted from if Cloud keeps no cursor for the
        store: the cursor this process's reports reached, else the newest event when it
        started. Cloud keeps the store's cursor unless ``replaces_cursor`` names it.
        With ``if_changed``, nothing is sent when the registration declares what the last
        one Cloud accepted did, and the knowledge is listed again only when its signal moved
        or a listed entry expired.
        """
        if self._start_cursor is None:
            self._start_cursor = await newest_event_sequence(self._app)
        if start_cursor is None:
            start_cursor = self._start_cursor if self._cursor is None else self._cursor
        # A pass's change check follows its identity check, so the store is the one it saw.
        store_id = self._store_id if if_changed else await _session_store_identity(self._app)
        # Read before the signal, and the signal before listing: a change committed during
        # the listing moves the next pass's signal, and an event past ``covered`` waits for it.
        covered = await newest_event_sequence(self._app)
        signal = await self._knowledge_signal()
        listed = self._listed
        if (
            not if_changed
            or listed is None
            or not _same_signal(signal, self._signal)
            or (listed.expires_at is not None and listed.expires_at <= datetime.now(UTC))
        ):
            listed = await _registered_knowledge(
                self._app, _sanitizer(self._app, SecretRedactor(self._config.token))
            )
        while True:
            registration, registered = await _build_registration(
                self._app,
                project_root=self._project_root,
                start_cursor=start_cursor,
                transport_redactor=SecretRedactor(self._config.token),
                store_id=store_id,
                replaces_cursor=replaces_cursor,
                settings_schema=not self._settings_schema_refused,
                model_slots=not self._model_slots_refused,
                connection_slots=not self._connection_slots_refused,
                connection_slot_events=not self._connection_slot_events_refused,
                connection_slot_settings=not self._connection_slot_settings_refused,
                listed=listed,
            )
            declared = (_declared(registration), registered)
            if if_changed and declared == self._declared:
                # Nothing to send; remember the listing so the next pass needn't repeat it.
                self._listed, self._signal, self._covered = listed, signal, covered
                return
            if_changed = False
            try:
                answer = await self._send("PUT", self._route(), registration)
            except CloudRegistryRefused as refused:
                if not self._leave_out_refused(refused, registration):
                    raise
                continue
            break
        self._registered = registered
        self._store_id = store_id
        self._cursor = self._cursor_from(answer.get("usage_cursor"))
        self._declared = declared
        self._listed, self._signal, self._covered = listed, signal, covered
        # Cloud counts the Agent's use with the Release that registered last.
        self._not_current = False

    def _leave_out_refused(
        self, refused: CloudRegistryRefused, registration: CloudRegistration
    ) -> bool:
        """Leave out of later registrations what Cloud refused with 422; False when nothing
        sent can be left out.

        Cloud names the refused part's code (``detail.also`` lists the other parts' refusals
        when it refused more than one). An unnamed 422 leaves out the newest optional part
        first. A Cloud from before an optional part refuses the whole registration for the
        unknown field (``registration_invalid`` on ``registration``, its message naming the
        field): that part is left out, and such a refusal naming none sent is raised. A Cloud
        from before connection slots' events refuses slots that carry them for that unknown
        field: the slots are then declared without their events, with a warning naming the
        slots whose connector events it won't send. Any other named 422 leaves out only the
        settings schema. What is left out stays out for the process's life, so a Cloud
        upgraded while the process runs gets the declarations only once it restarts.

        A Cloud that refuses slots' settings, for that unknown field or for what they hold,
        gets only the slots that have none: the others are left out whole, with a warning
        naming them.
        """

        if refused.status != 422:
            return False
        handled = _handled_slots(registration.connection_slots)
        # Only the events are new to a Cloud from before them: the slots stay, without them.
        events_unknown = refused.slot_events_unknown and bool(handled)
        if events_unknown:
            logger.warning(
                "This Cayu Cloud predates slot event declarations. Registering the slots "
                "without their events for %s (on_connection_event). GitHub App events can't "
                "be routed by these declarations; once Cayu Cloud is upgraded, restart or "
                "redeploy the Agent to declare them.",
                ", ".join(handled),
            )
            self._connection_slot_events_refused = True
        configured = _slots_with_settings(registration.connection_slots)
        # The slots without settings stay; one with settings is never sent without them.
        settings_refused = refused.slot_settings_refused and bool(configured)
        if settings_refused:
            logger.warning(
                "Cayu Cloud refused the settings of this Release's connection slots; registering "
                "without the slots that have settings (%s), so Cloud can't offer them when its "
                "slots are bound%s. They are declared again when the Agent restarts.",
                ", ".join(slot["name"] for slot in configured),
                _unsent_events(configured),
            )
            self._connection_slot_settings_refused = True
        also = refused.detail.get("also")
        also_codes = {
            item.get("code")
            for item in (also if isinstance(also, list) else [also])
            if isinstance(item, dict)
        }
        sent = [part for part in _OPTIONAL_PARTS if getattr(registration, part) is not None]
        if refused.code in _REFUSED_PARTS:
            dropped = {_REFUSED_PARTS[refused.code]} | {
                _REFUSED_PARTS[code] for code in also_codes if code in _REFUSED_PARTS
            }
        elif refused.code is None:
            dropped = set(sent[:1])
        elif (
            refused.code == "registration_invalid" and refused.detail.get("field") == "registration"
        ):
            dropped = set(refused.named_parts)
        else:
            # Another named refusal is never about the slots; the settings schema keeps
            # its earlier fallback.
            dropped = {"settings_schema"}
        dropped &= set(sent)
        if events_unknown or settings_refused:
            dropped.discard("connection_slots")
        if "connection_slots" in dropped:
            logger.warning(
                "Cayu Cloud refused this Release's connection slots; registering without them, "
                "so Cloud can't offer them when its slots are bound%s.",
                _unsent_events(registration.connection_slots),
            )
            self._connection_slots_refused = True
        if "model_slots" in dropped:
            logger.warning(
                "Cayu Cloud refused this Release's model slots; registering without them, so "
                "Cloud can't bind its models and its slots use their declared defaults."
            )
            self._model_slots_refused = True
        if "settings_schema" in dropped:
            logger.warning(
                "Cayu Cloud refused this Release's managed settings schema; "
                "registering without it, so Cloud can't manage its Agent settings."
            )
            self._settings_schema_refused = True
        return events_unknown or settings_refused or bool(dropped)

    async def _knowledge_signal(
        self,
    ) -> tuple[list[tuple[KnowledgeStore, Any]], tuple[int | None, ...]]:
        """The stores registration reads and each one's newest change sequence: one cheap
        read per store, never a listing. A store that can't answer gives None, so a change
        in it is seen only with another signal's."""
        sources = application_knowledge_sources(self._app, include_factories=False)
        stores: list[KnowledgeStore] = []
        for store, _ in sources:
            if not any(store is seen for seen in stores):
                stores.append(store)
        sequences: list[int | None] = []
        for store in stores:
            try:
                sequences.append(await store.newest_change_sequence())
            except NotImplementedError:
                sequences.append(None)
        return sources, tuple(sequences)

    async def _replace_unreachable_cursor(self) -> bool:
        """Hand back a cursor past this store's newest event; return whether Cloud took it.

        Cloud's cursor came from a report of this store's sequence, so a store whose newest
        event, read after Cloud answered, is below it holds another history: restored from a
        backup, or started over without an identity. Counting resumes from its newest event.
        """
        cursor = self._cursor
        if cursor is None:
            return False
        if self._replacement is None or self._replacement[0] != cursor:
            newest = await newest_event_sequence(self._app)
            if cursor <= newest:
                return False
            self._replacement = (cursor, newest)
        _, start = self._replacement
        await self.register(start_cursor=start, replaces_cursor=cursor)
        self._replacement = None
        return self._cursor is None or self._cursor <= start

    async def publish_once(self) -> bool:
        """Register if needed, then report one window of use; return whether more is ready.

        A pass that follows a sleep registers again when what it would register has changed:
        a scoped store built since, an entry added, edited, approved, archived or expired.
        Draining a backlog doesn't read the knowledge again.
        """
        idle, self._draining = not self._draining, False
        self._draining = await self._publish(idle=idle)
        return self._draining

    async def _publish(self, *, idle: bool) -> bool:
        try:
            if self._registered is None:
                await self.register()
            elif (identity := await _session_store_identity(self._app)) != self._store_id:
                # The database was replaced under this process: count the new store from now.
                # Its start is kept until Cloud answers, so a retry doesn't skip events.
                self._cursor = await newest_event_sequence(self._app)
                self._store_id = identity
                self._registered = None
                # A pending rewind belongs only to the store that requested it.
                self._replacement = None
                await self.register()
            elif idle and not self._not_current:
                # Before the report, so its allowlist already holds what the window looked up.
                # Cloud keeps the store's cursor: this sends no replaces_cursor.
                await self.register(if_changed=True)
            assert self._registered is not None
            report, more = await _cloud_usage_report(
                self._app,
                self._registered,
                after=self._cursor,
                # A Release that isn't current doesn't register changes; its reports are
                # refused until it takes over, and the one that takes over isn't held back.
                covered=None if self._not_current else self._covered,
            )
            if report is None:
                # Nothing new, or Cloud's cursor is past everything this store holds.
                more = await self._replace_unreachable_cursor()
            else:
                report = report.model_copy(update={"store_id": self._store_id})
                answer = await self._send("POST", self._route("/usage"), report)
                self._cursor = self._cursor_from(answer.get("usage_cursor"))
                if self._cursor is None:
                    self._cursor = report.through
                if self._not_current:
                    # This Release counts the Agent's use again (it took over from one that
                    # went silent): register again, so Cloud shows what it declares.
                    self._not_current = False
                    self._declared = None
            return more
        except CloudRegistryRefused as refused:
            if refused.status == 409 and refused.code == "usage_cursor":
                # Another process or an earlier lost answer moved Cloud's cursor.
                self._cursor = self._cursor_from(refused.detail.get("cursor"))
                return True
            if refused.status == 409 and refused.code in {"not_registered", "store_not_registered"}:
                # Cloud forgot the registration or this store's cursor: register again, from
                # where this store's use was counted.
                self._registered = None
                return True
            if refused.status == 409 and refused.code == "release_not_current":
                # A newer Release counts this Agent's use; report again later.
                self._not_current = True
                return False
            if refused.status in {401, 404, 413, 422}:
                raise _ReporterStopped from None
            raise

    async def run(self) -> None:
        while True:
            delay = _RETRY_SECONDS
            try:
                if await self.publish_once():
                    delay = 0.0
            except _ReporterStopped:
                logger.warning(
                    "Cayu Cloud refused this Agent's registry credential or registration; "
                    "tool and knowledge reporting stopped until the service restarts."
                )
                return
            except Exception:
                # Never log credentials, response bodies, exception strings or URLs.
                logger.warning("Cayu Cloud registry reporting failed; retrying in 30 seconds.")
            await asyncio.sleep(delay)


@asynccontextmanager
async def cloud_inventory_lifespan(
    app: CayuApp, *, project_root: Path | None = None
) -> AsyncIterator[None]:
    """Register on server startup when Cloud binds the Agent's registry credential."""
    if os.environ.get(CLOUD_REGISTRY_TOKEN_ENV) is None:
        yield
        return
    if app.release_identity is None:
        raise ValueError("Cloud registration requires CAYU_RELEASE_ID or app.release_identity.")
    config = CloudInventoryConfig.from_environment(release_id=app.release_identity.id)
    assert config is not None
    async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
        publisher = CloudInventoryPublisher(app, config, client=client, project_root=project_root)
        task = asyncio.create_task(publisher.run(), name="cayu-cloud-inventory")
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
