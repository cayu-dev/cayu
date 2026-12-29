"""Deploy check must verify the project source being uploaded, not an installed copy."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import types
from collections.abc import Iterator
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import pytest

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_deploy_check import run_cloud_deploy_check
from cayu.cli._serve_readiness import GENERATED_AUTH_MODULE
from cayu.cli.check import serve_inbox_access_findings
from cayu.cli.project import ProjectError

_SERVE = "cayu serve --host 0.0.0.0 --port 8000"
_ENV_AUTH = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("CAYU_CLOUD_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CLOUD_SOURCE_CHECK_ACCESS", raising=False)
    prefixes = (
        "my_src_agent",
        "my_unrec_agent",
        "my_src_service",
        "my_inbox_agent",
        "thirdparty_auth_pkg",
        "src",
        "acme",
        "myns",
        "my_src_side_effect",
    )
    for name in list(sys.modules):
        if name.partition(".")[0] in prefixes:
            sys.modules.pop(name, None)
    yield
    for name in list(sys.modules):
        if name.partition(".")[0] in prefixes:
            sys.modules.pop(name, None)


def _write_manifest(project: Path, command: str = _SERVE) -> None:
    (project / "cayu-cloud.toml").write_text(
        "\n".join(
            (
                "schema_version = 2",
                'application = "src-layout-agent"',
                'name = "Src Layout Agent"',
                'version = "0.1.0"',
                f'entrypoint = "{command}"',
                'capabilities = ["model.generate"]',
                "cpu_millis = 1000",
                "memory_mb = 2048",
                "timeout_seconds = 900",
                'environment = "python"',
                'compatibility = "cayu>=0.1,<1"',
                'policy_version = "cayu-egress-v1"',
                "",
                "[web]",
                f"command = {json.dumps(command)}",
                "port = 8000",
                "",
            )
        ),
        encoding="utf-8",
    )


def _src_project(
    root: Path,
    *,
    auth_body: str = "def auth(request):\n    return None\n",
    name: str = "src-layout-agent",
    dependencies: str = '["cayu[server]>=0.16.3"]',
    serve_auth: str = "my_src_agent.auth:auth",
    extra_pyproject: str = "",
    write_auth_file: bool = True,
    lock_text: str = "version = 1\n",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
        f"dependencies = {dependencies}\n\n"
        '[tool.cayu]\nfactory = "my_src_agent.app:build_app"\n\n'
        f'[tool.cayu.serve]\nauth = "{serve_auth}"\n'
        f"{extra_pyproject}",
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(lock_text, encoding="utf-8")
    pkg = root / "src" / "my_src_agent"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    if write_auth_file:
        (pkg / "auth.py").write_text(auth_body, encoding="utf-8")
    return root


def _write_dist_info(
    site_packages: Path,
    *,
    name: str,
    version: str = "0.1.0",
    direct_url: dict[str, Any] | None = None,
    pth_name: str | None = None,
    pth_lines: tuple[str, ...] = (),
) -> Path:
    site_packages.mkdir(parents=True, exist_ok=True)
    dist_name = name.replace("-", "_")
    dist_info = site_packages / f"{dist_name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    record_entries = [f"{dist_info.name}/METADATA,,"]
    if direct_url is not None:
        (dist_info / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")
        record_entries.append(f"{dist_info.name}/direct_url.json,,")
    if pth_name is not None:
        (site_packages / pth_name).write_text("\n".join(pth_lines) + "\n", encoding="utf-8")
        record_entries.append(f"{pth_name},,")
    (dist_info / "RECORD").write_text("\n".join(record_entries) + "\n", encoding="utf-8")
    return dist_info


def _cloud(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, Any]:
    code = cloud_cli.run_cloud_cli(arguments)
    return code, json.loads(capsys.readouterr().out)


def _service_source(module_name: str) -> str:
    return f"""
import os
from fastapi import HTTPException, Request
from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    PlaceholderOperatorAccess,
    PlaceholderProductAccess,
    ServiceIdentityStoreKind,
    create_agent_service,
)


class Store:
    category = ServiceIdentityStoreKind.DURABLE
    async def reserve(self, **kwargs): raise AssertionError
    async def find(self, **kwargs): raise AssertionError
    async def find_by_session_id(self, **kwargs): raise AssertionError
    async def claim_execution(self, **kwargs): raise AssertionError
    async def heartbeat_execution(self, **kwargs): raise AssertionError
    async def release_execution(self, **kwargs): raise AssertionError
    async def record_result_receipt(self, **kwargs): raise AssertionError
    async def record_recovery_status(self, **kwargs): raise AssertionError
    async def finish(self, **kwargs): raise AssertionError


async def authenticate(request: Request):
    raise HTTPException(status_code=401)


def build_app():
    app = CayuApp(
        session_store=SQLiteSessionStore("runtime.db"),
        task_store=SQLiteTaskStore("runtime.db"),
        enable_logging=False,
    )
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="{module_name}", model="scripted-model"))
    return app


def build_service(*, mode, project_context=None):
    configured = os.environ.get("CLOUD_SOURCE_CHECK_ACCESS") == "configured"
    return create_agent_service(
        build_app(),
        agent_name="{module_name}",
        mode=mode,
        project_context=project_context,
        product_access=(
            AuthenticatedProductAccess(dependency=authenticate)
            if configured
            else PlaceholderProductAccess()
        ),
        operator_access=(
            AuthenticatedAccess(dependency=authenticate)
            if configured
            else PlaceholderOperatorAccess()
        ),
        product_store=Store(),
    )
"""


def _src_service_project(
    root: Path,
    *,
    name: str = "src-service-agent",
    dependencies: str = '["cayu[server]>=0.16.3"]',
    module_source: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.1.0"\n'
        f"dependencies = {dependencies}\n\n"
        "[tool.cayu]\n"
        'factory = "my_src_service.service:build_app"\n'
        'service_factory = "my_src_service.service:build_service"\n',
        encoding="utf-8",
    )
    (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    pkg = root / "src" / "my_src_service"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "service.py").write_text(
        _service_source("my_src_service") if module_source is None else module_source,
        encoding="utf-8",
    )
    return root


def test_src_layout_broken_auth_fails_despite_good_copy_on_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _src_project(tmp_path / "project", auth_body="auth = 123\n")
    _write_manifest(project)
    other = tmp_path / "other_env"
    other_pkg = other / "my_src_agent"
    other_pkg.mkdir(parents=True)
    (other_pkg / "__init__.py").write_text("", encoding="utf-8")
    (other_pkg / "auth.py").write_text("def auth(request):\n    return None\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(other))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "failed"
    assert check.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)

    code, payload = _cloud(["init", str(project), "--check"], capsys)
    assert code == 2
    assert payload["error"]["category"] == "deploy_check_failed"
    assert "SERVE_AUTH_TARGET_UNRESOLVABLE" in payload["error"]["message"]

    def no_cloud(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("rejected deploy must not contact Cloud")

    monkeypatch.setattr(cloud_cli, "_cloud_client", no_cloud)
    deploy_code, deploy_payload = _cloud(["deploy", str(project)], capsys)
    assert deploy_code == 2
    assert deploy_payload["error"]["category"] == "deploy_check_failed"
    assert [item["code"] for item in deploy_payload["error"]["deploy_check"]["blocking"]] == [
        "SERVE_AUTH_TARGET_UNRESOLVABLE"
    ]

    bundle_out = tmp_path / "out.tar.gz"
    bundle_code = main(["cloud", "bundle", str(project), "--output", str(bundle_out)])
    bundle_payload = json.loads(capsys.readouterr().out)
    assert bundle_code == 2
    assert bundle_payload["error"]["category"] == "deploy_check_failed"
    assert not bundle_out.exists()


def test_uninstalled_src_layout_project_is_checked_from_source(tmp_path: Path) -> None:
    broken = _src_project(tmp_path / "broken", auth_body="auth = 123\n")
    check = run_cloud_deploy_check(broken, serves_web=True, web_command=_SERVE)
    assert check.status == "failed"
    assert check.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)

    missing = _src_project(tmp_path / "missing", write_auth_file=False)
    check_missing = run_cloud_deploy_check(missing, serves_web=True, web_command=_SERVE)
    assert check_missing.status == "failed"
    assert check_missing.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)

    valid = _src_project(tmp_path / "valid", auth_body="def auth(request):\n    return None\n")
    check_valid = run_cloud_deploy_check(valid, serves_web=True, web_command=_SERVE)
    assert check_valid.status == "passed"
    assert check_valid.codes == ()


@pytest.mark.parametrize(
    ("source_dir", "backend_config"),
    [
        ("python", '\n[tool.uv.build-backend]\nmodule-root = "python"\n'),
        ("lib", '\n[tool.setuptools.package-dir]\n"" = "lib"\n'),
        ("pkgs", '\n[tool.hatch.build.targets.wheel]\npackages = ["pkgs/my_src_agent"]\n'),
    ],
)
def test_configured_package_dir_source_roots_are_checked(
    tmp_path: Path, source_dir: str, backend_config: str
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "custom-root-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "my_src_agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "my_src_agent.auth:auth"\n'
        f"{backend_config}",
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    pkg = project / source_dir / "my_src_agent"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "auth.py").write_text("auth = 123\n", encoding="utf-8")

    check_broken = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check_broken.status == "failed"
    assert check_broken.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)

    (pkg / "auth.py").write_text("def auth(request):\n    return None\n", encoding="utf-8")
    check_valid = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check_valid.status == "passed"


@pytest.mark.parametrize("with_direct_url", [True, False])
def test_non_editable_installed_project_returns_unavailable_without_importing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    with_direct_url: bool,
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("auth module must not be imported")\n',
    )
    _write_manifest(project)
    site_packages = tmp_path / "venv" / "site-packages"
    installed_pkg = site_packages / "my_src_agent"
    installed_pkg.mkdir(parents=True)
    (installed_pkg / "__init__.py").write_text("", encoding="utf-8")
    (installed_pkg / "auth.py").write_text(
        'raise AssertionError("installed copy must not be imported")\n', encoding="utf-8"
    )
    direct_url = {"url": project.resolve().as_uri(), "dir_info": {}} if with_direct_url else None
    _write_dist_info(site_packages, name="src-layout-agent", direct_url=direct_url)
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert "src-layout-agent" in check.reason
    assert str(site_packages) in check.reason

    code, payload = _cloud(["init", str(project), "--check"], capsys)
    assert code == 0
    assert payload["result"]["deploy_check"]["status"] == "unavailable"
    assert str(site_packages) in payload["result"]["deploy_check"]["reason"]


def test_sibling_editable_install_returns_unavailable_naming_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("must not import when sibling is editable")\n',
    )
    sibling = tmp_path / "sibling_worktree"
    sibling.mkdir()
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(
        site_packages,
        name="src-layout-agent",
        direct_url={"url": sibling.resolve().as_uri(), "dir_info": {"editable": True}},
        pth_name="_editable.pth",
        pth_lines=(str(sibling / "src"),),
    )
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(sibling.resolve()) in check.reason


def test_stale_pth_pointing_outside_root_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("must not import when .pth is stale")\n',
    )
    stale_dir = tmp_path / "other_checkout" / "src"
    stale_dir.mkdir(parents=True)
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(
        site_packages,
        name="src-layout-agent",
        direct_url={"url": project.resolve().as_uri(), "dir_info": {"editable": True}},
        pth_name="_editable.pth",
        pth_lines=(str(stale_dir),),
    )
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(stale_dir) in check.reason


def test_renamed_project_non_editable_install_from_root_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        name="renamed-agent",
        auth_body='raise AssertionError("must not import")\n',
    )
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(
        site_packages,
        name="old-agent-name",
        direct_url={"url": project.resolve().as_uri(), "dir_info": {}},
    )
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert "old-agent-name" in check.reason
    assert str(site_packages) in check.reason


def test_symlinked_editable_install_of_root_checks_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_root = _src_project(tmp_path / "real_project", auth_body="auth = 123\n")
    link_root = tmp_path / "linked_project"
    link_root.symlink_to(real_root)
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(
        site_packages,
        name="src-layout-agent",
        direct_url={"url": link_root.as_uri(), "dir_info": {"editable": True}},
        pth_name="_editable.pth",
        pth_lines=(str(link_root / "src"),),
    )
    monkeypatch.syspath_prepend(str(site_packages))

    broken = run_cloud_deploy_check(real_root, serves_web=True, web_command=_SERVE)
    assert broken.status == "failed"
    assert broken.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)

    (real_root / "src" / "my_src_agent" / "auth.py").write_text(
        "def auth(request):\n    return None\n", encoding="utf-8"
    )
    valid = run_cloud_deploy_check(link_root, serves_web=True, web_command=_SERVE)
    assert valid.status == "passed"


def test_in_tree_egg_info_is_not_treated_as_non_editable_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(tmp_path / "project", auth_body="def auth(request):\n    return None\n")
    egg_info = project / "src" / "src_layout_agent.egg-info"
    egg_info.mkdir(parents=True)
    (egg_info / "PKG-INFO").write_text(
        "Metadata-Version: 2.1\nName: src-layout-agent\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(project / "src"))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed"


def test_file_only_auth_checks_still_pass_with_non_editable_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(site_packages, name="src-layout-agent", direct_url=None)
    monkeypatch.syspath_prepend(str(site_packages))

    env_project = _src_project(tmp_path / "env_proj", serve_auth=_ENV_AUTH)
    assert run_cloud_deploy_check(env_project, serves_web=True, web_command=_SERVE).status == (
        "passed"
    )

    gen_project = _src_project(
        tmp_path / "gen_proj",
        serve_auth=GENERATED_AUTH_MODULE.target,
    )
    (gen_project / GENERATED_AUTH_MODULE.path).write_text(
        GENERATED_AUTH_MODULE.content, encoding="utf-8"
    )
    assert run_cloud_deploy_check(gen_project, serves_web=True, web_command=_SERVE).status == (
        "passed"
    )


def test_blocking_file_findings_still_fail_with_non_editable_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(site_packages, name="src-layout-agent", direct_url=None)
    monkeypatch.syspath_prepend(str(site_packages))

    missing_extra = _src_project(tmp_path / "no_extra", dependencies='["cayu>=0.16.3"]')
    check_extra = run_cloud_deploy_check(missing_extra, serves_web=True, web_command=_SERVE)
    assert check_extra.status == "failed"
    assert check_extra.codes == ("SERVE_SERVER_EXTRA_MISSING",)

    dev_project = _src_project(tmp_path / "dev_proj")
    check_dev = run_cloud_deploy_check(dev_project, serves_web=True, web_command="cayu serve --dev")
    assert check_dev.status == "failed"
    assert check_dev.codes == ("SERVE_DEV_MODE",)

    stale_lock = (
        'version = 1\nrevision = 3\nrequires-python = ">=3.11"\n\n'
        '[[package]]\nname = "different-agent"\nversion = "0.1.0"\n'
        'source = { virtual = "." }\n'
    )
    out_of_date = _src_project(tmp_path / "stale_lock", lock_text=stale_lock)
    check_lock = run_cloud_deploy_check(out_of_date, serves_web=True, web_command=_SERVE)
    assert check_lock.status == "failed"
    assert check_lock.codes == ("DEPLOY_LOCK_OUT_OF_DATE",)

    worker_project = _src_project(
        tmp_path / "worker_proj",
        extra_pyproject='\n[tool.cayu.workers]\nsync = "my_src_agent.worker:run"\n',
    )
    check_worker = run_cloud_deploy_check(
        worker_project,
        serves_web=True,
        web_command=_SERVE,
        worker_command="cayu worker sync --processes 0",
    )
    assert check_worker.status == "failed"
    assert any(code.startswith("WORKER_") for code in check_worker.codes)


def test_public_service_mismatch_and_src_layout_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_service_project(tmp_path / "svc")
    check_placeholder = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check_placeholder.status == "failed"
    assert check_placeholder.codes == (
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
    )

    monkeypatch.setenv("CLOUD_SOURCE_CHECK_ACCESS", "configured")
    assert run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE).status == "passed"

    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(site_packages, name="src-service-agent", direct_url=None)
    monkeypatch.syspath_prepend(str(site_packages))

    non_editable_project = _src_service_project(
        tmp_path / "svc_non_editable",
        module_source='raise AssertionError("service must not be imported")\n',
    )
    check_non_editable = run_cloud_deploy_check(
        non_editable_project, serves_web=True, web_command=_SERVE
    )
    assert check_non_editable.status == "unavailable"
    assert check_non_editable.reason is not None
    assert str(site_packages) in check_non_editable.reason

    # Blocking file findings still fail even when the public service cannot be checked.
    missing_extra_svc = _src_service_project(
        tmp_path / "svc_no_extra",
        dependencies='["cayu>=0.16.3"]',
        module_source='raise AssertionError("service must not be imported")\n',
    )
    check_no_extra = run_cloud_deploy_check(missing_extra_svc, serves_web=True, web_command=_SERVE)
    assert check_no_extra.status == "failed"
    assert check_no_extra.codes == ("SERVE_SERVER_EXTRA_MISSING",)


def test_preexisting_sys_modules_evicted_and_restored(tmp_path: Path) -> None:
    project = _src_project(tmp_path / "project", auth_body="auth = 123\n")
    foreign_pkg = types.ModuleType("my_src_agent")
    foreign_pkg.__file__ = str(tmp_path / "elsewhere" / "my_src_agent" / "__init__.py")
    foreign_auth = types.ModuleType("my_src_agent.auth")
    foreign_auth.__file__ = str(tmp_path / "elsewhere" / "my_src_agent" / "auth.py")
    foreign_auth.__dict__["auth"] = lambda request: None
    sys.modules["my_src_agent"] = foreign_pkg
    sys.modules["my_src_agent.auth"] = foreign_auth

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "failed"
    assert check.codes == ("SERVE_AUTH_TARGET_UNRESOLVABLE",)
    assert sys.modules["my_src_agent"] is foreign_pkg
    assert sys.modules["my_src_agent.auth"] is foreign_auth


@pytest.mark.parametrize("source_kind", ["editable", "directory"])
def test_workspace_local_uv_lock_package_mismatch_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_kind: str
) -> None:
    lock_text = (
        "version = 1\n\n"
        '[[package]]\nname = "src-layout-agent"\nversion = "0.1.0"\n'
        'source = { virtual = "." }\n\n'
        '[[package]]\nname = "shared-auth"\nversion = "0.1.0"\n'
        f'source = {{ {source_kind} = "packages/shared-auth" }}\n'
    )
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("must not import when workspace package mismatches")\n',
        lock_text=lock_text,
    )
    (project / "packages" / "shared-auth").mkdir(parents=True)
    other_pkg_dir = tmp_path / "other_checkout" / "packages" / "shared-auth"
    other_pkg_dir.mkdir(parents=True)
    site_packages = tmp_path / "venv" / "site-packages"
    direct_url = (
        {"url": other_pkg_dir.resolve().as_uri(), "dir_info": {"editable": True}}
        if source_kind == "editable"
        else {"url": (project / "packages" / "shared-auth").resolve().as_uri(), "dir_info": {}}
    )
    _write_dist_info(site_packages, name="shared-auth", direct_url=direct_url)
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert "shared-auth" in check.reason
    expected_path = (
        str(other_pkg_dir.resolve()) if source_kind == "editable" else str(site_packages)
    )
    assert expected_path in check.reason
    if source_kind == "directory":
        assert "editable = true" in check.reason
    else:
        assert "Run `uv sync`" in check.reason


def test_custom_meta_path_finder_shadowing_returns_unavailable_without_importing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(tmp_path / "project", auth_body="auth = 123\n")
    other_origin = tmp_path / "other_checkout" / "src" / "my_src_agent" / "__init__.py"
    other_origin.parent.mkdir(parents=True)
    other_origin.write_text("", encoding="utf-8")

    class _ExplodingLoader(Loader):
        def create_module(self, spec: ModuleSpec) -> None:
            raise AssertionError("shadowed loader must not execute")

        def exec_module(self, module: types.ModuleType) -> None:
            raise AssertionError("shadowed loader must not execute")

    class _ShadowFinder(MetaPathFinder):
        def __init__(self, target_top: str, origin: Path) -> None:
            self._target_top = target_top
            self._origin = origin

        def find_spec(
            self,
            fullname: str,
            path: object = None,
            target: types.ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname == self._target_top:
                return ModuleSpec(
                    fullname,
                    _ExplodingLoader(),
                    origin=os.fspath(self._origin),
                    is_package=True,
                )
            return None

    finder = _ShadowFinder("my_src_agent", other_origin)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(other_origin) in check.reason

    # Same protection for service_factory / factory targets.
    svc_project = _src_service_project(tmp_path / "svc_shadowed")
    other_svc_origin = tmp_path / "other_checkout" / "src" / "my_src_service" / "__init__.py"
    other_svc_origin.parent.mkdir(parents=True)
    other_svc_origin.write_text("", encoding="utf-8")
    svc_finder = _ShadowFinder("my_src_service", other_svc_origin)
    monkeypatch.setattr(sys, "meta_path", [svc_finder, *sys.meta_path])

    svc_check = run_cloud_deploy_check(svc_project, serves_web=True, web_command=_SERVE)
    assert svc_check.status == "unavailable"
    assert svc_check.reason is not None
    assert str(other_svc_origin) in svc_check.reason

    # Same protection for [tool.cayu.serve].inbox_access.
    inbox_project = tmp_path / "inbox_shadowed"
    inbox_project.mkdir()
    (inbox_project / "pyproject.toml").write_text(
        '[project]\nname = "inbox-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "my_inbox_agent.app:build_app"\n\n'
        '[tool.cayu.serve]\ninbox_access = "my_inbox_agent.access:rule"\n',
        encoding="utf-8",
    )
    inbox_pkg = inbox_project / "src" / "my_inbox_agent"
    inbox_pkg.mkdir(parents=True)
    (inbox_pkg / "__init__.py").write_text("", encoding="utf-8")
    (inbox_pkg / "access.py").write_text("def rule(app): return None\n", encoding="utf-8")
    other_inbox = tmp_path / "other_checkout" / "src" / "my_inbox_agent" / "__init__.py"
    other_inbox.parent.mkdir(parents=True)
    other_inbox.write_text("", encoding="utf-8")
    inbox_finder = _ShadowFinder("my_inbox_agent", other_inbox)
    monkeypatch.setattr(sys, "meta_path", [inbox_finder, *sys.meta_path])

    with pytest.raises(ProjectError) as exc_info:
        serve_inbox_access_findings(inbox_project)
    assert str(other_inbox) in str(exc_info.value)


def test_unrecognized_layout_shadowed_by_sys_path_or_in_root_venv_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "unrec-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "my_unrec_agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "my_unrec_agent.auth:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    # Unrecognized source folder (neither root nor src/ nor declared in pyproject.toml).
    unrec_pkg = project / "custom_zone" / "my_unrec_agent"
    unrec_pkg.mkdir(parents=True)
    (unrec_pkg / "__init__.py").write_text("", encoding="utf-8")
    (unrec_pkg / "auth.py").write_text("auth = 123\n", encoding="utf-8")

    # Shadowed by an installed copy inside root/.venv/lib/.../site-packages (inside root!).
    in_root_site = project / ".venv" / "lib" / "python3.14" / "site-packages"
    shadow_pkg = in_root_site / "my_unrec_agent"
    shadow_pkg.mkdir(parents=True)
    (project / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (shadow_pkg / "__init__.py").write_text("", encoding="utf-8")
    (shadow_pkg / "auth.py").write_text(
        'raise AssertionError("venv copy inside root must not be imported")\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(in_root_site))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(shadow_pkg) in check.reason

    # Also shadowed by an external directory on sys.path (e.g. PYTHONPATH).
    external_dir = tmp_path / "external_pythonpath"
    external_pkg = external_dir / "my_unrec_agent"
    external_pkg.mkdir(parents=True)
    (external_pkg / "__init__.py").write_text("", encoding="utf-8")
    (external_pkg / "auth.py").write_text(
        'raise AssertionError("external PYTHONPATH copy must not be imported")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(external_dir))

    check_ext = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check_ext.status == "unavailable"
    assert check_ext.reason is not None
    assert str(external_pkg) in check_ext.reason


def test_init_and_check_deploy_surface_non_editable_install_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("auth module must not be imported")\n',
    )
    (project / "src" / "my_src_agent" / "app.py").write_text(
        'raise AssertionError("app module must not be imported")\n', encoding="utf-8"
    )
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(site_packages, name="src-layout-agent", direct_url=None)
    monkeypatch.syspath_prepend(str(site_packages))

    init_code, init_payload = _cloud(["init", str(project)], capsys)
    assert init_code == 0
    assert init_payload["result"]["deploy_check"]["status"] == "unavailable"
    assert str(site_packages) in init_payload["result"]["deploy_check"]["reason"]
    assert any(str(site_packages) in w for w in init_payload["result"].get("warnings", ()))

    monkeypatch.chdir(project)
    check_code = main(["check", "--deploy", "--json"])
    check_payload = json.loads(capsys.readouterr().out)
    assert check_code == 2
    assert check_payload["error"]["code"] == "PROJECT_CHECK_FAILED"
    assert str(site_packages) in check_payload["error"]["message"]


def test_fake_distribution_monkeypatch_is_respected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("must not import")\n',
    )
    fake_site = tmp_path / "fake_site_packages"

    class _FakeDist(importlib.metadata.Distribution):
        @property
        def name(self) -> str:
            return "src-layout-agent"

        def read_text(self, filename: str) -> str | None:
            if filename == "METADATA":
                return "Metadata-Version: 2.1\nName: src-layout-agent\nVersion: 0.1.0\n"
            return None

        def locate_file(self, path: str | os.PathLike[str]) -> Path:
            return fake_site / path

    monkeypatch.setattr(importlib.metadata, "distributions", lambda: [_FakeDist()])

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(fake_site) in check.reason


def test_flat_layout_src_package_with_init_is_not_added_as_source_root(
    tmp_path: Path,
) -> None:
    from cayu.cli.project import _project_source_roots

    project = tmp_path / "flat_src_pkg"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "flat-src-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "src.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "src.auth:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    src_pkg = project / "src"
    src_pkg.mkdir()
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    (src_pkg / "httpx.py").write_text(
        'raise AssertionError("src/httpx.py must not shadow third-party httpx")\n',
        encoding="utf-8",
    )
    (src_pkg / "auth.py").write_text(
        "import httpx\n\ndef auth(request):\n    return httpx.Client\n",
        encoding="utf-8",
    )

    assert _project_source_roots(project) == (project.resolve(),)
    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed"


def test_third_party_auth_target_is_not_falsely_flagged_by_nested_test_or_non_python_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    third_party = tmp_path / "third_party_site"
    tp_pkg = third_party / "thirdparty_auth_pkg"
    tp_pkg.mkdir(parents=True)
    (tp_pkg / "__init__.py").write_text(
        "def authenticate(request):\n    return None\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(third_party))

    project = _src_project(
        tmp_path / "project",
        serve_auth="thirdparty_auth_pkg:authenticate",
    )
    # Scenario A1: nested submodule inside src/ package.
    nested_src = project / "src" / "my_src_agent" / "integrations"
    nested_src.mkdir(parents=True)
    (nested_src / "__init__.py").write_text("", encoding="utf-8")
    (nested_src / "thirdparty_auth_pkg.py").write_text("x = 1\n", encoding="utf-8")
    # Scenario A2: nested submodule inside flat regular package.
    flat_pkg = project / "flat_pkg"
    flat_pkg.mkdir()
    (flat_pkg / "__init__.py").write_text("", encoding="utf-8")
    (flat_pkg / "thirdparty_auth_pkg.py").write_text("x = 1\n", encoding="utf-8")
    # Scenario A3: test directories.
    for test_dir in ("tests", "test"):
        (project / test_dir).mkdir()
        (project / test_dir / "thirdparty_auth_pkg.py").write_text("x = 1\n", encoding="utf-8")
    # Scenario B: non-Python directory at root with same name.
    non_py = project / "thirdparty_auth_pkg"
    non_py.mkdir()
    (non_py / "README.md").write_text("# docs only\n", encoding="utf-8")

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed"


def test_workspace_package_src_egg_info_is_not_treated_as_non_editable_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_text = (
        "version = 1\n\n"
        '[[package]]\nname = "src-layout-agent"\nversion = "0.1.0"\n'
        'source = { virtual = "." }\n\n'
        '[[package]]\nname = "shared-auth"\nversion = "0.1.0"\n'
        'source = { editable = "packages/shared-auth" }\n'
    )
    project = _src_project(
        tmp_path / "project",
        auth_body="def auth(request):\n    return None\n",
        lock_text=lock_text,
    )
    ws_src = project / "packages" / "shared-auth" / "src"
    egg_info = ws_src / "shared_auth.egg-info"
    egg_info.mkdir(parents=True)
    (egg_info / "PKG-INFO").write_text(
        "Metadata-Version: 2.1\nName: shared-auth\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(ws_src))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed"

    # An .egg-info inside a virtualenv nested under the workspace package is still caught.
    venv_site = (
        project / "packages" / "shared-auth" / ".venv" / "lib" / "python3.14" / "site-packages"
    )
    venv_egg = venv_site / "shared_auth.egg-info"
    venv_egg.mkdir(parents=True)
    (project / "packages" / "shared-auth" / ".venv" / "pyvenv.cfg").write_text(
        "home = /usr/bin\n", encoding="utf-8"
    )
    (venv_egg / "PKG-INFO").write_text(
        "Metadata-Version: 2.1\nName: shared-auth\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(venv_site))

    check_venv = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check_venv.status == "unavailable"
    assert check_venv.reason is not None
    assert "shared-auth" in check_venv.reason


def test_nested_pth_file_in_package_data_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body="def auth(request):\n    return None\n",
    )
    site_packages = tmp_path / "venv" / "site-packages"
    dist_info = _write_dist_info(
        site_packages,
        name="src-layout-agent",
        direct_url={"url": project.resolve().as_uri(), "dir_info": {"editable": True}},
        pth_name="_editable.pth",
        pth_lines=(str(project / "src"),),
    )
    nested_pth = site_packages / "my_src_agent" / "fixtures" / "sample.pth"
    nested_pth.parent.mkdir(parents=True)
    nested_pth.write_text("/outside/unrelated/fixture/path\n", encoding="utf-8")
    with (dist_info / "RECORD").open("a", encoding="utf-8") as stream:
        stream.write("my_src_agent/fixtures/sample.pth,,\n")
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed"


def test_malformed_empty_file_url_in_direct_url_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _src_project(
        tmp_path / "project",
        auth_body='raise AssertionError("must not import on malformed direct_url")\n',
    )
    site_packages = tmp_path / "venv" / "site-packages"
    _write_dist_info(
        site_packages,
        name="src-layout-agent",
        direct_url={"url": "file://", "dir_info": {"editable": True}},
    )
    monkeypatch.chdir(project)
    monkeypatch.syspath_prepend(str(site_packages))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert "src-layout-agent" in check.reason


def test_pep420_namespace_package_with_sibling_installed_portion_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "acme-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "acme.agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "acme.agent.auth:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    agent_pkg = project / "acme" / "agent"
    agent_pkg.mkdir(parents=True)
    # Intentionally no project/acme/__init__.py (PEP 420 namespace package).
    (agent_pkg / "__init__.py").write_text("", encoding="utf-8")
    (agent_pkg / "auth.py").write_text("def auth(request):\n    return None\n", encoding="utf-8")
    (agent_pkg / "app.py").write_text(
        "from cayu import AgentSpec, CayuApp\n"
        "from cayu.evals import ScriptedModelProvider\n\n"
        "def build_app():\n"
        "    app = CayuApp(enable_logging=False)\n"
        "    app.register_provider(ScriptedModelProvider([]), default=True)\n"
        "    app.register_agent(AgentSpec(name='agent', model='scripted-model'))\n"
        "    return app\n",
        encoding="utf-8",
    )

    dep_site = tmp_path / "dep_site"
    common_pkg = dep_site / "acme" / "common"
    common_pkg.mkdir(parents=True)
    (common_pkg / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(dep_site))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed", check

    monkeypatch.chdir(project)
    code = main(["check", "--deploy", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    assert "error" not in payload


def test_pep420_namespace_package_shadowed_target_subpackage_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unrecognized custom layout with PEP 420 namespace package acme.agent shadowed by site/acme/agent.
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "acme-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "acme.agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "acme.agent.auth:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    local_agent = project / "custom_ns" / "acme" / "agent"
    local_agent.mkdir(parents=True)
    (local_agent / "__init__.py").write_text("", encoding="utf-8")
    (local_agent / "auth.py").write_text("auth = 123\n", encoding="utf-8")

    site_dir = tmp_path / "site"
    site_agent = site_dir / "acme" / "agent"
    site_agent.mkdir(parents=True)
    (site_agent / "__init__.py").write_text(
        'raise AssertionError("shadowed namespace subpackage must not execute")\n',
        encoding="utf-8",
    )
    (site_agent / "auth.py").write_text("def auth(request):\n    return None\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site_dir))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(site_agent) in check.reason

    # Also test a custom MetaPathFinder returning a namespace spec where site/acme comes ahead of proj/acme.
    src_project = tmp_path / "src_project"
    src_project.mkdir()
    (src_project / "pyproject.toml").write_text(
        '[project]\nname = "acme-src-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "acme.agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "acme.agent.auth:auth"\n',
        encoding="utf-8",
    )
    (src_project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    src_agent = src_project / "src" / "acme" / "agent"
    src_agent.mkdir(parents=True)
    (src_agent / "__init__.py").write_text("", encoding="utf-8")
    (src_agent / "auth.py").write_text("auth = 123\n", encoding="utf-8")

    class _NamespaceShadowFinder(MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: object = None,
            target: types.ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname == "acme" and path is None:
                spec = ModuleSpec("acme", loader=None, is_package=True)
                spec.submodule_search_locations = [
                    os.fspath(site_dir / "acme"),
                    os.fspath(src_project / "src" / "acme"),
                ]
                return spec
            return None

    monkeypatch.setattr(sys, "meta_path", [_NamespaceShadowFinder(), *sys.meta_path])
    check_finder = run_cloud_deploy_check(src_project, serves_web=True, web_command=_SERVE)
    assert check_finder.status == "unavailable"
    assert check_finder.reason is not None
    assert str(site_agent) in check_finder.reason


@pytest.mark.parametrize("import_style", ["direct", "absolute_helper", "relative_helper"])
def test_src_layout_import_side_effect_is_blocked_before_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_style: str,
) -> None:
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            'factory = "app:build_app"',
            'factory = "my_src_side_effect.app:build_app"',
        ),
        encoding="utf-8",
    )
    pkg = project / "src" / "my_src_side_effect"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    sentinel = project / "executed.flag"
    side_effect_line = f'open({json.dumps(str(sentinel))}, "w").write("ran")\n'
    app_tail = (
        "from cayu import AgentSpec, CayuApp\n"
        "from cayu.evals import ScriptedModelProvider\n\n"
        "def build_app():\n"
        "    app = CayuApp(enable_logging=False)\n"
        "    app.register_provider(ScriptedModelProvider([]), default=True)\n"
        "    app.register_agent(AgentSpec(name='agent', model='scripted-model'))\n"
        "    return app\n"
    )
    if import_style == "direct":
        (pkg / "app.py").write_text(side_effect_line + app_tail, encoding="utf-8")
    elif import_style == "absolute_helper":
        (pkg / "helper.py").write_text(side_effect_line + "VALUE = 1\n", encoding="utf-8")
        (pkg / "app.py").write_text(
            "from my_src_side_effect import helper\n" + app_tail, encoding="utf-8"
        )
    else:
        (pkg / "helper.py").write_text(side_effect_line + "VALUE = 1\n", encoding="utf-8")
        (pkg / "app.py").write_text("from . import helper\n" + app_tail, encoding="utf-8")

    monkeypatch.chdir(project)
    code = main(["check", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert not sentinel.exists(), "module with top-level side effect must not execute"
    assert code == 1, payload
    codes = {item["code"] for item in payload["diagnostics"]}
    assert "SCAFFOLD_IMPORT_SIDE_EFFECT" in codes


def test_nested_pep420_namespace_without_init_files_checks_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "nested-ns-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "myns.agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "myns.agent.auth:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    # Intentionally zero __init__.py files at myns/ or myns/agent/.
    agent_dir = project / "myns" / "agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "auth.py").write_text("def auth(request):\n    return None\n", encoding="utf-8")
    (agent_dir / "app.py").write_text(
        "from cayu import AgentSpec, CayuApp\n"
        "from cayu.evals import ScriptedModelProvider\n\n"
        "def build_app():\n"
        "    app = CayuApp(enable_logging=False)\n"
        "    app.register_provider(ScriptedModelProvider([]), default=True)\n"
        "    app.register_agent(AgentSpec(name='agent', model='scripted-model'))\n"
        "    return app\n",
        encoding="utf-8",
    )

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed", check

    monkeypatch.chdir(project)
    code = main(["check", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    assert "error" not in payload
    codes = {item["code"] for item in payload.get("diagnostics", ())}
    assert "SCAFFOLD_APPLICATION_LOAD_FAILED" not in codes


def test_third_party_three_part_nested_namespace_target_is_not_flagged_as_shadowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "acme-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "acme.agent.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "acme.platform.auth:authenticate"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    local_agent = project / "acme" / "agent"
    local_agent.mkdir(parents=True)
    (local_agent / "__init__.py").write_text("", encoding="utf-8")
    (local_agent / "app.py").write_text("def build_app(): return None\n", encoding="utf-8")

    # Third-party distribution provides acme.platform.auth with zero __init__.py files.
    site_dir = tmp_path / "third_party_site"
    platform_dir = site_dir / "acme" / "platform"
    platform_dir.mkdir(parents=True)
    (platform_dir / "auth.py").write_text(
        "def authenticate(request):\n    return None\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(site_dir))

    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "passed", check


def test_shadowed_nested_pep420_namespace_target_returns_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "acme-platform-agent"\nversion = "0.1.0"\n'
        'dependencies = ["cayu[server]>=0.16.3"]\n\n'
        '[tool.cayu]\nfactory = "acme.platform.app:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "acme.platform.app:auth"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    # Zero __init__.py files at acme/ or acme/platform/.
    local_platform = project / "src" / "acme" / "platform"
    local_platform.mkdir(parents=True)
    (local_platform / "app.py").write_text("auth = 123\n", encoding="utf-8")

    site_dir = tmp_path / "site"
    site_platform = site_dir / "acme" / "platform"
    site_platform.mkdir(parents=True)
    (site_platform / "app.py").write_text(
        'raise AssertionError("shadowed nested namespace module must not execute")\n',
        encoding="utf-8",
    )

    class _NestedNamespaceShadowFinder(MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: object = None,
            target: types.ModuleType | None = None,
        ) -> ModuleSpec | None:
            if fullname == "acme" and path is None:
                spec = ModuleSpec("acme", loader=None, is_package=True)
                spec.submodule_search_locations = [
                    os.fspath(site_dir / "acme"),
                    os.fspath(project / "src" / "acme"),
                ]
                return spec
            return None

    monkeypatch.setattr(sys, "meta_path", [_NestedNamespaceShadowFinder(), *sys.meta_path])
    check = run_cloud_deploy_check(project, serves_web=True, web_command=_SERVE)
    assert check.status == "unavailable"
    assert check.reason is not None
    assert str(site_platform / "app.py") in check.reason
