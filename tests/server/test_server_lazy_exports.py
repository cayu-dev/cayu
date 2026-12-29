"""`cayu.server` resolves its public names on first use so small submodules stay light."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

_EXPECTED_SERVER_ALL = [
    "AuthConfigurationError",
    "AuthContext",
    "AuthDependency",
    "AuthenticatedAccess",
    "AuthenticatedProductAccess",
    "BasicAuth",
    "BearerTokenAuth",
    "BrowserControlServerConfig",
    "CayuService",
    "ControlPlaneRoles",
    "CorsConfig",
    "DashboardConfig",
    "DashboardStaticFiles",
    "DevelopmentProductAccess",
    "DocsConfig",
    "EvalReportingAccess",
    "EvalsConfig",
    "EvaluationPromotionConfig",
    "OidcBearerAuth",
    "OidcSigningKeys",
    "OidcTokenError",
    "OpenAccess",
    "OperatorAccess",
    "PlaceholderOperatorAccess",
    "PlaceholderProductAccess",
    "ProductAccess",
    "ProductExecutionClaimLost",
    "ProductIdempotencyConflict",
    "ProductOperation",
    "ProductOperationExecutionClaim",
    "ProductOperationReservation",
    "ProductOperationSettlementConflict",
    "ProductOperationStore",
    "ProductPrincipal",
    "ProductRecoveryStatus",
    "ProductResultReceipt",
    "ProductResultReceiptConflict",
    "ProjectControlPlaneContext",
    "ProxyIdentityAuth",
    "PublicServiceManifest",
    "RequestTimingConfig",
    "RuntimeStoreDurability",
    "ServerAccessConfig",
    "ServerApiConfig",
    "ServerConfig",
    "ServerLifecycleConfig",
    "ServiceIdentityStoreKind",
    "ServiceMode",
    "WebAppError",
    "create_agent_service",
    "create_router",
    "create_server",
    "event_to_sse_data",
    "mount_cayu",
    "mount_dashboard",
    "serve_web_app",
]


def _run_fresh_python(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_importing_etag_does_not_load_application_or_evals() -> None:
    completed = _run_fresh_python(
        """
import sys
import cayu.server.etag

assert "cayu.applications" not in sys.modules
assert "cayu.server._application" not in sys.modules
assert "cayu.server.routes" not in sys.modules
evals_loaded = sorted(
    name for name in sys.modules if name == "cayu.evals" or name.startswith("cayu.evals.")
)
assert evals_loaded == [], evals_loaded
"""
    )
    assert completed.returncode == 0, completed.stderr


def test_every_server_public_export_imports_and_matches_expected_list() -> None:
    completed = _run_fresh_python(
        f"""
import sys
import cayu.server

expected = {_EXPECTED_SERVER_ALL!r}
assert sorted(cayu.server.__all__) == sorted(expected)
assert len(cayu.server.__all__) == len(expected)

# Resolving one lightweight export does not load the full application or evals.
assert cayu.server.BrowserControlServerConfig is not None
assert "cayu.server._application" not in sys.modules
assert not any(
    name == "cayu.evals" or name.startswith("cayu.evals.") for name in sys.modules
)

for name in expected:
    assert getattr(cayu.server, name) is not None, name
    assert name in dir(cayu.server), name
"""
    )
    assert completed.returncode == 0, completed.stderr


def test_missing_fastapi_allows_package_import_and_guides_on_public_access() -> None:
    completed = _run_fresh_python(
        """
import importlib.abc
import sys

class _BlockFastAPI(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "fastapi" or name.startswith("fastapi."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _BlockFastAPI())

import cayu.server

for name in ("create_server", "ServiceMode"):
    try:
        getattr(cayu.server, name)
    except RuntimeError as exc:
        assert "cayu[server]" in str(exc), (name, str(exc))
    else:
        raise AssertionError(f"cayu.server.{name} resolved without fastapi")

for submodule in ("cayu.server.etag", "cayu.server.auth", "cayu.server.cloud_webhooks"):
    try:
        __import__(submodule)
    except RuntimeError as exc:
        assert "cayu[server]" in str(exc), (submodule, str(exc))
        assert isinstance(exc.__cause__, ModuleNotFoundError), (submodule, exc.__cause__)
    else:
        raise AssertionError(f"{submodule} imported without fastapi")

try:
    getattr(cayu.server, "not_a_real_server_export")
except AttributeError:
    pass
else:
    raise AssertionError("unknown attribute did not raise AttributeError")
"""
    )
    assert completed.returncode == 0, completed.stderr
