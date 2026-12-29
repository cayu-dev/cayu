"""Read and validate an application's session-store identity."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cayu.applications import CayuApp

_STORE_IDENTITY = re.compile(r"[0-9a-f]{32}")


async def _store_identity(app: CayuApp) -> str:
    identity = await app.session_store.read_store_identity()
    if type(identity) is not str or _STORE_IDENTITY.fullmatch(identity) is None:
        raise ValueError("The session store returned an invalid store identity.")
    return identity
