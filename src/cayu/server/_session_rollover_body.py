"""The request body of ``POST /sessions/{session_id}/rollover``."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonBlankString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class RollOverSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    successor_session_id: NonBlankString | None = Field(
        default=None,
        description=(
            "The successor's session id. Without it one is derived from the source's "
            "position, so a retry from the same position returns the same successor."
        ),
    )
    seed: str | None = Field(
        default=None,
        description=(
            "Text the successor starts from in place of the source's summary. The model "
            "is told that the application wrote it."
        ),
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="The successor's own session metadata."
    )
