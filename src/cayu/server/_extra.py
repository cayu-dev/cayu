"""Check optional ``cayu[server]`` dependencies without importing the server stack."""

from __future__ import annotations

import sys
from importlib.util import find_spec
from typing import NoReturn

SERVER_EXTRA_PACKAGES = frozenset({"fastapi", "starlette", "sse_starlette", "uvicorn"})
SERVER_EXTRA_REQUIRED = ("fastapi", "starlette", "sse_starlette")
SERVER_EXTRA_ERROR = (
    "Cayu's server requires the optional server packages. "
    'Install them with `pip install "cayu[server]"`.'
)


def reraise_missing_server_extra(exc: ModuleNotFoundError) -> NoReturn:
    """Remap missing ``cayu[server]`` packages to an installation hint; re-raise others."""

    if (exc.name or "").partition(".")[0] in SERVER_EXTRA_PACKAGES:
        raise RuntimeError(SERVER_EXTRA_ERROR) from exc
    raise exc


def require_server_extra(*packages: str) -> None:
    """Fail with the ``cayu[server]`` installation hint when a server dependency is absent."""

    required = packages or SERVER_EXTRA_REQUIRED
    for package in required:
        if package in sys.modules:
            if sys.modules[package] is None:
                raise RuntimeError(SERVER_EXTRA_ERROR) from ModuleNotFoundError(
                    f"import of {package} halted; None in sys.modules", name=package
                )
            continue
        try:
            spec = find_spec(package)
        except ModuleNotFoundError as exc:
            reraise_missing_server_extra(exc)
        if spec is None:
            raise RuntimeError(SERVER_EXTRA_ERROR) from ModuleNotFoundError(
                f"No module named {package!r}", name=package
            )
