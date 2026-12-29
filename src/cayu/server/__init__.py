"""Cayu server — FastAPI-based control plane.

Usage::

    import os

    from cayu import CayuApp
    from cayu.server import BasicAuth, ServerConfig, create_server

    app = CayuApp(session_store=..., task_store=..., knowledge_store=...)
    app.register_agent(...)

    server = create_server(
        app,
        config=ServerConfig.protected(
            BasicAuth(username="admin", password=os.environ["CAYU_SERVER_PASSWORD"]),
            deployment_name="production",
        ),
    )

    # Run with: uvicorn my_module:server --port 8000
    # The bundled CAYU runtime dashboard is served at /cayu by default.
"""

from typing import Any as _Any

from cayu._api import resolve_export as _resolve_export
from cayu._api import wildcard_names as _wildcard_names
from cayu.server._exports import EXPORTS as _EXPORTS
from cayu.server._exports import PUBLIC_NAMES as _PUBLIC_NAMES
from cayu.server._extra import (
    require_server_extra as _require_server_extra,
)
from cayu.server._extra import (
    reraise_missing_server_extra as _reraise_missing_server_extra,
)

__all__ = _wildcard_names(_PUBLIC_NAMES, _EXPORTS)


def __getattr__(name: str) -> _Any:
    if name not in _EXPORTS:
        return _resolve_export(name, globals(), _EXPORTS)
    _require_server_extra()
    try:
        return _resolve_export(name, globals(), _EXPORTS)
    except ModuleNotFoundError as exc:
        _reraise_missing_server_extra(exc)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
