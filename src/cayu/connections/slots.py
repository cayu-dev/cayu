"""Connection slots an application declares: the outside systems it reaches, by name.

A connector toolkit's tools carry the slot they call through (``Tool.connection_slots``), and
registering them with an agent declares it, with the toolkit's connectors and the scopes those
tools need. A slot called without a toolkit is declared with ``CayuApp.require_connection(slot,
connectors=..., scopes=..., description=...)``, which also overrides a toolkit's connectors or
description for its slot. Cayu Cloud receives the declarations when the
Release registers and offers them when an admin binds the Agent's slots, so the admin picks the
slot, sees which connectors it expects and the scopes it needs, and doesn't type its name. A
declaration is a hint for people: the broker still serves whatever the slot is bound to, with the
binding's scopes, and an undeclared slot can still be bound. A slot's ``events`` are the ones the
application's ``on_connection_event`` handlers take through it, which Cloud reads to send a
connector's events (a GitHub App's) only to the Agents that handle them.

A slot's ``settings`` are a JSON object that belongs to its one connector. Cayu carries them as
given and doesn't read them; only ``require_connection`` gives them, never a toolkit's tools.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from cayu._validation import copy_durable_json_object, freeze_json_value, thaw_json_value
from cayu.connections.client import _SLOT

#: A slot name, and a connector id: 1-63 lowercase letters, digits or interior hyphens.
CONNECTION_SLOT_PATTERN = _SLOT
#: A scope a slot needs: 1-128 printable characters without spaces.
CONNECTION_SCOPE_PATTERN = re.compile(r"^[!-~]{1,128}$")
MAX_CONNECTION_SLOTS = 64
MAX_SLOT_CONNECTORS = 16
MAX_SLOT_SCOPES = 64
MAX_CONNECTION_SLOT_DESCRIPTION_LENGTH = 200
#: An event a slot takes: the sender's event (``app_mention``, ``push``), or an event and its
#: action (``pull_request.opened``).
CONNECTION_EVENT_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}(\.[a-z][a-z0-9_]{0,63})?")
#: The most events one connection slot takes.
MAX_SLOT_EVENTS = 32


def _distinct(values: tuple[str, ...], what: str) -> tuple[str, ...]:
    if len(set(values)) != len(values):
        raise ValueError(f"A connection slot names each {what} once.")
    return tuple(sorted(values))


def event_matches(declared: str, event: str) -> bool:
    """``pull_request`` takes every action of the event; ``pull_request.opened`` only that."""

    return event == declared or event.startswith(declared + ".")


class ConnectionSlot(BaseModel):
    """One declared connection slot: its name, the connectors it expects (none: any), the scopes
    its calls need, a line for people, and the events its ``on_connection_event`` handlers take.

    ``CayuApp.connection_slots()`` fills ``events`` from those handlers alone and replaces any
    given with a declaration, so the handlers are the one place an application names them.
    ``settings`` are a JSON object for the slot's connector, on a slot that names exactly one.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: StrictStr
    connectors: tuple[StrictStr, ...] = Field(default=(), max_length=MAX_SLOT_CONNECTORS)
    scopes: tuple[StrictStr, ...] = Field(default=(), max_length=MAX_SLOT_SCOPES)
    description: StrictStr | None = Field(
        default=None, max_length=MAX_CONNECTION_SLOT_DESCRIPTION_LENGTH
    )
    events: tuple[StrictStr, ...] = Field(default=(), max_length=MAX_SLOT_EVENTS)
    settings: Mapping[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not CONNECTION_SLOT_PATTERN.fullmatch(value):
            raise ValueError(
                "A connection slot is 1-63 lowercase letters, digits or interior hyphens."
            )
        return value

    @field_validator("connectors")
    @classmethod
    def _connectors(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not all(CONNECTION_SLOT_PATTERN.fullmatch(connector) for connector in value):
            raise ValueError(
                "A connector id is 1-63 lowercase letters, digits or interior hyphens."
            )
        return _distinct(value, "connector")

    @field_validator("scopes")
    @classmethod
    def _scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not all(CONNECTION_SCOPE_PATTERN.fullmatch(scope) for scope in value):
            raise ValueError("A scope is 1-128 printable characters without spaces.")
        return _distinct(value, "scope")

    @field_validator("description")
    @classmethod
    def _description(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or not value.isprintable()):
            raise ValueError("A connection slot's description is one non-blank line.")
        return value

    @field_validator("events")
    @classmethod
    def _events(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not all(CONNECTION_EVENT_PATTERN.fullmatch(event) for event in value):
            raise ValueError(
                "An event is an event such as 'push', or an event and action such as "
                "'pull_request.opened'."
            )
        events = _distinct(value, "event")
        for event in events:
            for other in events:
                if other != event and event_matches(event, other):
                    raise ValueError(
                        f"A connection slot names {event}, which takes every action, and "
                        f"{other}; name one."
                    )
        return events

    @field_validator("settings", mode="plain")
    @classmethod
    def _settings(cls, value: object) -> Mapping[str, Any] | None:
        if value is None:
            return None
        given = dict(value) if isinstance(value, Mapping) else value
        return freeze_json_value(copy_durable_json_object(given, "settings"))

    @field_serializer("settings")
    def _plain_settings(self, value: Mapping[str, Any] | None) -> dict[str, Any] | None:
        return thaw_json_value(value)

    @model_validator(mode="after")
    def _settings_belong_to_one_connector(self) -> ConnectionSlot:
        if self.settings is not None and len(self.connectors) != 1:
            raise ValueError(
                "A connection slot with settings names exactly one app in `connectors`."
            )
        return self

    def declaration(self) -> dict[str, Any]:
        """The slot as the agent registry publishes it: ``{"name", "connectors", "scopes",
        "description"?, "events"?}``, with ``events`` only where a handler takes some, so a
        Cloud from before them sees a slot without handlers as it always has. ``settings``
        come last, only where the slot was given some (an empty object is some)."""

        declared: dict[str, Any] = {
            "name": self.name,
            "connectors": list(self.connectors),
            "scopes": list(self.scopes),
        }
        if self.description is not None:
            declared["description"] = self.description
        if self.events:
            declared["events"] = list(self.events)
        if self.settings is not None:
            declared["settings"] = thaw_json_value(self.settings)
        return declared


def _combined(
    name: str,
    connectors: tuple[str, ...],
    scopes: set[str],
    description: str | None,
    settings: Mapping[str, Any] | None = None,
) -> ConnectionSlot:
    try:
        return ConnectionSlot(
            name=name,
            connectors=connectors,
            scopes=tuple(scopes),
            description=description,
            settings=settings,
        )
    except ValidationError as error:
        raise ValueError(
            f"The connection slot {name} needs more than {MAX_SLOT_SCOPES} scopes across its "
            "declarations."
        ) from error


def merged_slot(first: ConnectionSlot, second: ConnectionSlot) -> ConnectionSlot:
    """One slot as two tools declare it: their scopes together, the connectors both accept
    (no connectors accepts any), and the first description given (``first`` is the slot as
    the tools registered earlier declare it, so the earliest registered tool's description wins).
    Tools declare no settings, so the merged slot has none.

    Raises ``ValueError`` when both name connectors and share none.
    """

    if first.connectors and second.connectors:
        connectors = tuple(item for item in first.connectors if item in second.connectors)
        if not connectors:
            raise ValueError(
                f"The connection slot {first.name} is declared for the apps "
                f"{', '.join(first.connectors)} and for {', '.join(second.connectors)}, which "
                "share none; give the toolkits different slots."
            )
    else:
        connectors = first.connectors or second.connectors
    return _combined(
        first.name,
        connectors,
        {*first.scopes, *second.scopes},
        first.description or second.description,
    )


def overridden_slot(toolkit: ConnectionSlot, explicit: ConnectionSlot) -> ConnectionSlot:
    """A toolkit's slot with the application's own declaration of it: the declaration's
    connectors and description where it gives them, both's scopes, and the declaration's
    settings."""

    return _combined(
        toolkit.name,
        explicit.connectors or toolkit.connectors,
        {*toolkit.scopes, *explicit.scopes},
        explicit.description or toolkit.description,
        explicit.settings,
    )


__all__ = [
    "CONNECTION_EVENT_PATTERN",
    "CONNECTION_SCOPE_PATTERN",
    "CONNECTION_SLOT_PATTERN",
    "MAX_CONNECTION_SLOTS",
    "MAX_CONNECTION_SLOT_DESCRIPTION_LENGTH",
    "MAX_SLOT_CONNECTORS",
    "MAX_SLOT_EVENTS",
    "MAX_SLOT_SCOPES",
    "ConnectionSlot",
]
