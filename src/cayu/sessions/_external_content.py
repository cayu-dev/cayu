"""Text too large for a contract record, stored beside it and named by digest and length.

A record keeps an ``ExternalContentRef`` and stays within its own envelope. The body is
one opaque string, normally canonical JSON such as ``{"text": ...}``. Its owner commits it
in the transaction that commits the record, checks its own size limit first, and calls
``ExternalContentRef.require`` on every body it reads back. Nothing here authorizes a
read: that stays with the owner of the record.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from cayu._validation import require_durable_text
from cayu.collaboration._contracts import ContractValue

#: The most one stored body may hold. Each owner sets its own, lower limit.
MAX_EXTERNAL_CONTENT_BYTES = 16 * 1024 * 1024

ExternalContentOwnerKind = Literal[
    "session_operation", "peer_content", "context_view", "collaboration_request"
]


class ExternalContentUnavailable(RuntimeError):
    """A stored body is missing or is not the one its record names; nothing was returned."""

    def __init__(self) -> None:
        super().__init__("Stored content is unavailable.")


class ExternalContentConflict(ValueError):
    """Another body, or the same one for another session, is already stored for the owner."""

    def __init__(self) -> None:
        super().__init__("Stored content conflicts with the body its owner already has.")


class ExternalContentRef(ContractValue):
    """SHA-256 and length of a body's UTF-8 bytes; neither a location nor read authority."""

    sha256: Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
    byte_length: StrictInt = Field(ge=1, le=MAX_EXTERNAL_CONTENT_BYTES)

    @classmethod
    def of(cls, body: str) -> ExternalContentRef:
        raw = body.encode("utf-8")
        return cls(sha256=sha256(raw).hexdigest(), byte_length=len(raw))

    def require(self, body: str | None) -> str:
        """Return the exact named body, or refuse; never return part of it."""
        if type(body) is str:
            raw = body.encode("utf-8", "surrogatepass")
            if len(raw) == self.byte_length and sha256(raw).hexdigest() == self.sha256:
                return body
        raise ExternalContentUnavailable()


class ExternalContent(BaseModel):
    """One body with its owner. ``session_id`` is the session whose deletion erases it."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    owner_kind: ExternalContentOwnerKind
    owner_key: str = Field(min_length=1, max_length=2048)
    session_id: str | None
    body: str = Field(repr=False)

    @field_validator("body")
    @classmethod
    def bounded_durable_body(cls, value: str) -> str:
        require_durable_text(value, "external content")
        if not 0 < len(value.encode("utf-8")) <= MAX_EXTERNAL_CONTENT_BYTES:
            raise ValueError("Stored content is empty or exceeds its storage bound.")
        return value

    @property
    def ref(self) -> ExternalContentRef:
        return ExternalContentRef.of(self.body)


def operation_content_key(session_id: str, operation_key: str) -> str:
    """Owner key of the body beside one session operation record.

    Operation keys are unique within a session only. Both may contain any separator, so
    the session ID's length says where it ends: no two pairs share a key.
    """
    return f"{len(session_id)}:{session_id}/{operation_key}"


def _operation_owner(owner_key: str) -> tuple[str, str]:
    length, separator, rest = owner_key.partition(":")
    if separator and length.isascii() and length.isdecimal():
        session_id, operation_key = rest[: int(length)], rest[int(length) + 1 :]
        if operation_key and operation_content_key(session_id, operation_key) == owner_key:
            return session_id, operation_key
    raise ValueError("Stored content requires its exact operation owner.")


def operation_contents(session_id: str, bodies: dict[str, str]) -> tuple[ExternalContent, ...]:
    """Bodies of one session publication, by the key of the record each belongs to."""
    return tuple(
        ExternalContent(
            owner_kind="session_operation",
            owner_key=operation_content_key(session_id, key),
            session_id=session_id,
            body=body,
        )
        for key, body in bodies.items()
    )


def closure_row(owner_kind: str, owner_key: str, body: str) -> dict[str, str]:
    """One body as a session closure export lists it."""
    return {"owner_kind": owner_kind, "owner_key": owner_key, "body": body}


def require_content_read(owner_kind: str, owner_key: str) -> None:
    """A body needs the same private read scope as the operation record beside it."""
    if owner_kind != "session_operation":
        return
    from cayu.collaboration import _session_export_store as session_exports
    from cayu.sessions.exports import _require_session_export_target

    session_id, operation_key = _operation_owner(owner_key)
    session_exports.require_operation_key_access(operation_key, read=True)
    _require_session_export_target(session_id, operation_key)


class MemoryExternalContents:
    """Bodies of one in-memory store, changed only while its caller holds the store lock."""

    def __init__(self) -> None:
        self._contents: dict[tuple[str, str], ExternalContent] = {}

    def require_accepts(self, contents: tuple[ExternalContent, ...]) -> None:
        for content in contents:
            stored = self._contents.get((content.owner_kind, content.owner_key))
            if stored is not None and (
                stored.ref != content.ref
                or (
                    None not in (stored.session_id, content.session_id)
                    and stored.session_id != content.session_id
                )
            ):
                raise ExternalContentConflict()

    def put(self, contents: tuple[ExternalContent, ...]) -> None:
        self.require_accepts(contents)
        for content in contents:
            key = (content.owner_kind, content.owner_key)
            stored = self._contents.get(key)
            if content.session_id is None and stored is not None:
                content = content.model_copy(update={"session_id": stored.session_id})
            self._contents[key] = content

    def get(self, owner_kind: str, owner_key: str) -> str | None:
        content = self._contents.get((owner_kind, owner_key))
        return None if content is None else content.body

    def delete(self, owner_kind: str, owner_key: str) -> None:
        self._contents.pop((owner_kind, owner_key), None)

    def erase_session(self, session_id: str) -> None:
        self._contents = {
            key: content
            for key, content in self._contents.items()
            if content.session_id != session_id
        }

    def closure_rows(self, session_id: str) -> tuple[dict[str, str], ...]:
        return tuple(
            closure_row(content.owner_kind, content.owner_key, content.body)
            for _, content in sorted(self._contents.items())
            if content.session_id == session_id
        )
