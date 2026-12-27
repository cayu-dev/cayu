"""A session store base for tests that act right after a checkpoint change commits."""

from __future__ import annotations

from typing import Any


class AfterCheckpointWrite:
    """Mix in before a store: ``after_checkpoint_write`` runs after each committed change.

    A change commits alone, or together with the events that record it.
    """

    # A store vouches for each class that overrides one of its lifecycle methods.
    invocation_lifecycle_command_version = 1

    async def after_checkpoint_write(self, session_id: str) -> None:
        raise NotImplementedError

    async def transform_checkpoint(self, session_id: str, checkpoint_transform: Any) -> None:
        await super().transform_checkpoint(session_id, checkpoint_transform)  # type: ignore[misc]
        await self.after_checkpoint_write(session_id)

    async def publish_checkpoint_and_events(self, session_id: str, **kwargs: Any) -> Any:
        session = await super().publish_checkpoint_and_events(  # type: ignore[misc]
            session_id, **kwargs
        )
        await self.after_checkpoint_write(session_id)
        return session
