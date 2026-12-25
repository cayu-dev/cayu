"""Provider qualification of peer content before a session retains it."""

from __future__ import annotations

import inspect

from cayu.collaboration.peer_content import PeerContentAppendRequest, PeerContentUnavailable
from cayu.messages import Message, MessageRole
from cayu.providers.base import ModelProvider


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
