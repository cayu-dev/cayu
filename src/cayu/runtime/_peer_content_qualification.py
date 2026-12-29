"""Task and provider qualification of peer content before a session retains it."""

from __future__ import annotations

import inspect
from collections.abc import Callable

from cayu.collaboration.peer_content import (
    PeerContentAppendRequest,
    PeerContentReceipt,
    PeerContentUnavailable,
)
from cayu.messages import Message, MessageRole
from cayu.providers.base import ModelProvider
from cayu.runtime._task_execution_admission import require_ordinary_session_execution
from cayu.sessions._execution_profile_checkpoint import execution_profile_from_session_metadata
from cayu.sessions.records import Session
from cayu.sessions.store import SessionStore
from cayu.tasks.store import TaskStore
from cayu.vaults.redaction import SecretRedactor


def require_portable_peer_content(
    provider: ModelProvider,
    model: str,
    request: PeerContentAppendRequest,
    *,
    text: str | None,
) -> None:
    """Require that the provider can carry this peer content in a transcript."""
    qualification = provider.preflight_portable_messages(
        model=model,
        messages=[
            Message(
                role=MessageRole.ASSISTANT,
                content=(
                    request.occurrence.to_message_part(
                        append_key=request.append_key,
                        projection_id=request.append_key.projection_id,
                        operation_key=request.operation_key,
                        text=text,
                    ),
                ),
            )
        ],
        tools=[],
    )
    if qualification is not None:
        if inspect.iscoroutine(qualification):
            qualification.close()
        raise PeerContentUnavailable("Peer provider qualification must complete synchronously.")


class _TaskAdmissionRequired(Exception):
    def __init__(self, target: Session) -> None:
        self.identity = (target.id, target.instance_id)


async def append_task_qualified_peer_content(
    request: PeerContentAppendRequest,
    *,
    session_store: SessionStore,
    task_store: TaskStore | None,
    redactor: SecretRedactor,
    resolve_provider: Callable[[str], ModelProvider],
    pending_transcript_cursor: int | None,
    text: str | None,
) -> PeerContentReceipt:
    """Check task ownership outside the receiving store's transaction."""
    if type(request) is not PeerContentAppendRequest:
        raise TypeError("Peer append requires a PeerContentAppendRequest.")
    key = request.append_key
    checked: tuple[str, str] | None = None
    if key.creation_target is None:
        assert key.target_session_id is not None
        await require_ordinary_session_execution(
            key.target_session_id, admit_session=False, task_store=task_store, redactor=redactor
        )

    def qualify_target(target: Session) -> None:
        if key.creation_target is not None and task_store is not None:
            # Only the receiver can resolve a creation that won a concurrent
            # race. Leave its transaction before consulting the task store.
            if checked is None:
                raise _TaskAdmissionRequired(target)
            if checked != (target.id, target.instance_id):
                raise PeerContentUnavailable("Peer target changed during task admission.")
        profile = execution_profile_from_session_metadata(target.metadata)
        targets = [(target.provider_name, target.model)]
        if profile is not None and profile.model_failover is not None:
            targets = [
                (candidate.provider_name, candidate.model)
                for candidate in profile.model_failover.plan.candidates
            ]
        for provider_name, model in targets:
            provider = resolve_provider(provider_name)
            require_portable_peer_content(provider, model, request, text=text)

    async def append() -> PeerContentReceipt:
        return await session_store.append_peer_content(
            request,
            qualify_target=qualify_target,
            pending_transcript_cursor=pending_transcript_cursor,
            # A store written before this argument existed never sees it.
            **({} if text is None else {"text": text}),
        )

    try:
        return await append()
    except _TaskAdmissionRequired as required:
        checked = required.identity
    await require_ordinary_session_execution(
        checked[0], admit_session=False, task_store=task_store, redactor=redactor
    )
    # Recheck the exact target and all store fences before inserting anything.
    return await append()
