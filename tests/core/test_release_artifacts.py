from __future__ import annotations

import copy
import io
import json
import re
import runpy
import shutil
import stat
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from cayu.cli.guide import _GUIDES
from cayu.cli.lambda_microvm import _render_manifest
from cayu.runners.aws_lambda_microvm import LAMBDA_MICROVM_PROTOCOL_VERSION

_ROOT = Path(__file__).parents[2]
_SIDECAR_SOURCE = _ROOT / "examples" / "aws" / "lambda_microvm_sidecar"
_COMPILED_DASHBOARD_SOURCE = _ROOT / "src" / "cayu" / "server" / "dashboard"
_MANIFEST = "cayu-lambda-microvm-sidecar-manifest.json"
with (_ROOT / "pyproject.toml").open("rb") as _project_file:
    _PROJECT = tomllib.load(_project_file)["project"]
_VERSION = _PROJECT["version"]
_WHEEL_DIST_INFO = f"cayu-{_VERSION}.dist-info"
_DASHBOARD_SOURCE_BUNDLE_NAME = f"cayu-dashboard-source-{_VERSION}.zip"
_DASHBOARD_SOURCE_BUNDLE = (
    _ROOT / "src" / "cayu" / "data" / "dashboard_source" / _DASHBOARD_SOURCE_BUNDLE_NAME
)
_WHEEL_DASHBOARD_SOURCE = f"cayu/data/dashboard_source/{_DASHBOARD_SOURCE_BUNDLE_NAME}"
_SDIST_DASHBOARD_SOURCE = f"src/cayu/data/dashboard_source/{_DASHBOARD_SOURCE_BUNDLE_NAME}"
_DASHBOARD_PARTS_NAME = f"cayu-dashboard-parts-{_VERSION}.tgz"
_DASHBOARD_PARTS = _ROOT / "src" / "cayu" / "data" / "dashboard_parts" / _DASHBOARD_PARTS_NAME
_WHEEL_DASHBOARD_PARTS = f"cayu/data/dashboard_parts/{_DASHBOARD_PARTS_NAME}"
_SDIST_DASHBOARD_PARTS = f"src/cayu/data/dashboard_parts/{_DASHBOARD_PARTS_NAME}"

artifact_validator = runpy.run_path(str(_ROOT / "scripts" / "check_release_artifacts.py"))
validate_sdist = artifact_validator["validate_sdist"]
validate_wheel = artifact_validator["validate_wheel"]
validate_sidecar_equivalence = artifact_validator["validate_sidecar_equivalence"]
validate_dashboard_source_equivalence = artifact_validator["validate_dashboard_source_equivalence"]
validate_dashboard_parts_equivalence = artifact_validator["validate_dashboard_parts_equivalence"]
validate_docs_equivalence = artifact_validator["validate_docs_equivalence"]


def test_built_wheel_serve_startup_timeout_reaps_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = runpy.run_path(str(_ROOT / "scripts" / "smoke_built_wheel_serve.py"))
    start_server = smoke["_start_server"]
    processes: list[subprocess.Popen[str]] = []
    original_popen = subprocess.Popen

    def spawn(*args: object, **kwargs: object) -> subprocess.Popen[str]:
        process = original_popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        processes.append(process)
        return process

    def timeout(process: subprocess.Popen[str], port: int) -> None:
        raise TimeoutError("health startup deadline expired")

    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setitem(start_server.__globals__, "_available_port", lambda: 12345)
    monkeypatch.setitem(start_server.__globals__, "_wait_for_health", timeout)
    try:
        with pytest.raises(TimeoutError, match="health startup deadline expired"):
            start_server(tmp_path, {})
        assert len(processes) == 1
        assert processes[0].poll() is not None
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=5)


def _canonical_sidecar() -> dict[str, bytes]:
    return {
        path.relative_to(_SIDECAR_SOURCE).as_posix(): path.read_bytes()
        for path in _SIDECAR_SOURCE.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    }


def _canonical_compiled_dashboard() -> dict[str, bytes]:
    return {
        path.relative_to(_COMPILED_DASHBOARD_SOURCE).as_posix(): path.read_bytes()
        for path in _COMPILED_DASHBOARD_SOURCE.rglob("*")
        if path.is_file()
    }


def _valid_wheel_names(sidecar: dict[str, bytes] | None = None) -> set[str]:
    sidecar = sidecar or _canonical_sidecar()
    compiled_dashboard = _canonical_compiled_dashboard()
    return {
        *artifact_validator["_PUBLIC_LAYOUT_REQUIRED"],
        "cayu/__init__.py",
        "cayu/cli/_targets.py",
        "cayu/cli/__init__.py",
        "cayu/cli/console.py",
        *{f"cayu/docs/{name}" for name in artifact_validator["_DOC_FILES"]},
        "cayu/examples/__init__.py",
        "cayu/examples/order_support.py",
        "cayu/data/__init__.py",
        "cayu/data/default_model_catalog.json",
        "cayu/data/default_price_book.json",
        "cayu/data/public_api_imports.json",
        "cayu/data/sqlite_schema.json",
        *{f"cayu/guides/{filename}" for filename, _description in _GUIDES.values()},
        "cayu/server/browser_client/client.js",
        "cayu/server/browser_client/client.d.ts",
        _WHEEL_DASHBOARD_SOURCE,
        _WHEEL_DASHBOARD_PARTS,
        *{f"cayu/server/dashboard/{name}" for name in compiled_dashboard},
        *{f"{artifact_validator['_WHEEL_SIDECAR_PREFIX']}/{name}" for name in sidecar},
        f"{_WHEEL_DIST_INFO}/METADATA",
        f"{_WHEEL_DIST_INFO}/RECORD",
        f"{_WHEEL_DIST_INFO}/WHEEL",
        f"{_WHEEL_DIST_INFO}/entry_points.txt",
        f"{_WHEEL_DIST_INFO}/licenses/LICENSE",
        f"{_WHEEL_DIST_INFO}/licenses/NOTICE",
    }


def _core_metadata(project: dict[str, Any] | None = None) -> str:
    """Render the core-metadata headers Hatchling derives from ``[project]``."""
    project = _PROJECT if project is None else project
    lines = ["Metadata-Version: 2.4", "Name: cayu", f"Version: {project['version']}"]
    if "description" in project:
        lines.append(f"Summary: {project['description']}")
    lines.extend(f"Project-URL: {label}, {url}" for label, url in project.get("urls", {}).items())
    if project.get("keywords"):
        lines.append(f"Keywords: {','.join(project['keywords'])}")
    lines.extend(f"Classifier: {classifier}" for classifier in project.get("classifiers", ()))
    return "\n".join(lines) + "\n"


def _as_bytes(value: str | bytes) -> bytes:
    return value if isinstance(value, bytes) else value.encode()


def _write_wheel(
    path: Path,
    names: set[str],
    *,
    sidecar: dict[str, bytes] | None = None,
    contents_by_name: dict[str, str | bytes] | None = None,
    third_party_notice: str | None = None,
    symlink_name: str | None = None,
) -> None:
    sidecar = sidecar or _canonical_sidecar()
    compiled_dashboard = _canonical_compiled_dashboard()
    contents_by_name = contents_by_name or {}
    prefix = f"{artifact_validator['_WHEEL_SIDECAR_PREFIX']}/"
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            content: str | bytes = ""
            if name in {
                "cayu/guides/durable-operations.md",
                "cayu/guides/tool-effects.md",
            }:
                content = (_ROOT / "src" / name).read_bytes()
            if name.startswith(prefix) and name.removeprefix(prefix) in sidecar:
                content = sidecar[name.removeprefix(prefix)]
            dashboard_prefix = "cayu/server/dashboard/"
            if (
                name.startswith(dashboard_prefix)
                and name.removeprefix(dashboard_prefix) in compiled_dashboard
            ):
                content = compiled_dashboard[name.removeprefix(dashboard_prefix)]
            if name == _WHEEL_DASHBOARD_SOURCE:
                content = _DASHBOARD_SOURCE_BUNDLE.read_bytes()
            if name == _WHEEL_DASHBOARD_PARTS:
                content = _DASHBOARD_PARTS.read_bytes()
            if name == f"{_WHEEL_DIST_INFO}/METADATA":
                content = _core_metadata()
            if name in contents_by_name:
                content = contents_by_name[name]
            if (
                name == "cayu/server/dashboard/THIRD_PARTY_LICENSES.md"
                and third_party_notice is not None
            ):
                content = third_party_notice
            if name == symlink_name:
                member = zipfile.ZipInfo(name)
                member.create_system = 3
                member.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(member, "app.py")
            else:
                archive.writestr(name, _as_bytes(content))


def _write_sdist(
    path: Path,
    *,
    sidecar: dict[str, bytes] | None = None,
    additional_names: set[str] | None = None,
    omitted_names: set[str] | None = None,
    contents_by_name: dict[str, str | bytes] | None = None,
) -> None:
    sidecar = sidecar or _canonical_sidecar()
    compiled_dashboard = _canonical_compiled_dashboard()
    additional_names = additional_names or set()
    contents_by_name = contents_by_name or {}
    prefix = artifact_validator["_SDIST_SIDECAR_PREFIX"]
    names = (
        artifact_validator["_SDIST_REQUIRED"]
        | additional_names
        | {f"{prefix}/{name}" for name in sidecar}
        | {_SDIST_DASHBOARD_SOURCE, _SDIST_DASHBOARD_PARTS}
        | {f"src/cayu/server/dashboard/{name}" for name in compiled_dashboard}
    ) - (omitted_names or set())
    with tarfile.open(path, "w:gz") as archive:
        for relative_name in names:
            content: str | bytes = ""
            if relative_name in {
                "src/cayu/guides/durable-operations.md",
                "src/cayu/guides/tool-effects.md",
            }:
                content = (_ROOT / relative_name).read_bytes()
            if relative_name.startswith(f"{prefix}/"):
                sidecar_name = relative_name.removeprefix(f"{prefix}/")
                if sidecar_name in sidecar:
                    content = sidecar[sidecar_name]
            dashboard_prefix = "src/cayu/server/dashboard/"
            if (
                relative_name.startswith(dashboard_prefix)
                and relative_name.removeprefix(dashboard_prefix) in compiled_dashboard
            ):
                content = compiled_dashboard[relative_name.removeprefix(dashboard_prefix)]
            if relative_name == _SDIST_DASHBOARD_SOURCE:
                content = _DASHBOARD_SOURCE_BUNDLE.read_bytes()
            if relative_name == _SDIST_DASHBOARD_PARTS:
                content = _DASHBOARD_PARTS.read_bytes()
            if relative_name == "src/cayu/server/dashboard/THIRD_PARTY_LICENSES.md":
                content = compiled_dashboard["THIRD_PARTY_LICENSES.md"]
            if relative_name == "PKG-INFO":
                content = _core_metadata()
            if relative_name in contents_by_name:
                content = contents_by_name[relative_name]
            data = _as_bytes(content)
            member = tarfile.TarInfo(f"cayu-{_VERSION}/{relative_name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def _sidecar_with_nested_file() -> dict[str, bytes]:
    sidecar = _canonical_sidecar()
    sidecar["support/nested.txt"] = b"nested\n"
    files = {name: content for name, content in sidecar.items() if name != _MANIFEST}
    sidecar[_MANIFEST] = _render_manifest(
        files,
        cayu_version=_VERSION,
        protocol_version=LAMBDA_MICROVM_PROTOCOL_VERSION,
    )
    return sidecar


def _dashboard_bundle_with_manifest_value(field: str, value: str) -> bytes:
    output = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(_DASHBOARD_SOURCE_BUNDLE.read_bytes())) as source,
        zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as target,
    ):
        for member in source.infolist():
            content = source.read(member)
            if member.filename == "cayu-dashboard-source.json":
                manifest = json.loads(content)
                manifest[field] = value
                content = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
            target.writestr(member, content)
    return output.getvalue()


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize(
    "filename", [pytest.param(filename, id=topic) for topic, (filename, _) in _GUIDES.items()]
)
def test_release_requires_every_registered_guide(tmp_path: Path, kind: str, filename: str) -> None:
    if kind == "wheel":
        archive = tmp_path / "missing-guide.whl"
        member = f"cayu/guides/{filename}"
        _write_wheel(archive, _valid_wheel_names() - {member})
        validator = validate_wheel
    else:
        archive = tmp_path / "missing-guide.tar.gz"
        member = f"src/cayu/guides/{filename}"
        _write_sdist(archive, omitted_names={member})
        validator = validate_sdist
    with pytest.raises(ValueError, match=rf"missing required .*files: .*{re.escape(member)}"):
        validator(archive)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("doc_name", ["project-server.md", "recipes/ci-eval-reporting.md"])
def test_release_requires_shipped_doc_pages(tmp_path: Path, kind: str, doc_name: str) -> None:
    if kind == "wheel":
        archive = tmp_path / "missing-doc.whl"
        member = f"cayu/docs/{doc_name}"
        _write_wheel(archive, _valid_wheel_names() - {member})
        validator = validate_wheel
    else:
        archive = tmp_path / "missing-doc.tar.gz"
        member = f"docs/{doc_name}"
        _write_sdist(archive, omitted_names={member})
        validator = validate_sdist
    with pytest.raises(ValueError, match=rf"missing required .*files: .*{re.escape(member)}"):
        validator(archive)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("excluded", ["release-notes.md", "public-api-packages.json"])
def test_release_rejects_excluded_doc_files(tmp_path: Path, kind: str, excluded: str) -> None:
    if kind == "wheel":
        archive = tmp_path / "extra-doc.whl"
        _write_wheel(archive, _valid_wheel_names() | {f"cayu/docs/{excluded}"})
        with pytest.raises(ValueError, match="unexpected packaged documentation path"):
            validate_wheel(archive)
    else:
        archive = tmp_path / "extra-doc.tar.gz"
        _write_sdist(archive, additional_names={f"docs/{excluded}"})
        with pytest.raises(ValueError, match="unexpected source-distribution path"):
            validate_sdist(archive)


def test_validate_release_artifacts_require_identical_docs(tmp_path: Path) -> None:
    sdist = tmp_path / f"cayu-{_VERSION}.tar.gz"
    wheel = tmp_path / f"cayu-{_VERSION}-py3-none-any.whl"
    _write_sdist(sdist)
    _write_wheel(wheel, _valid_wheel_names())
    validate_docs_equivalence(sdist, wheel)

    with pytest.raises(ValueError, match="packaged documentation differs"):
        validate_docs_equivalence(
            sdist,
            wheel,
            sdist_docs={"project-server.md": b"source"},
            wheel_docs={"project-server.md": b"wheel"},
        )


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_release_requires_import_migration_inventory(tmp_path: Path, kind: str) -> None:
    if kind == "wheel":
        archive = tmp_path / "missing-migrations.whl"
        member = "cayu/data/public_api_imports.json"
        _write_wheel(archive, _valid_wheel_names() - {member})
        validator = validate_wheel
    else:
        archive = tmp_path / "missing-migrations.tar.gz"
        member = "src/cayu/data/public_api_imports.json"
        _write_sdist(archive, omitted_names={member})
        validator = validate_sdist
    with pytest.raises(ValueError, match=rf"missing required .*files: .*{re.escape(member)}"):
        validator(archive)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_release_requires_sqlite_schema_snapshot(tmp_path: Path, kind: str) -> None:
    if kind == "wheel":
        archive = tmp_path / "missing-sqlite-schema.whl"
        member = "cayu/data/sqlite_schema.json"
        _write_wheel(archive, _valid_wheel_names() - {member})
        validator = validate_wheel
    else:
        archive = tmp_path / "missing-sqlite-schema.tar.gz"
        member = "src/cayu/data/sqlite_schema.json"
        _write_sdist(archive, omitted_names={member})
        validator = validate_sdist
    with pytest.raises(ValueError, match=rf"missing required .*files: .*{re.escape(member)}"):
        validator(archive)


def test_validate_wheel_requires_application_anatomy_guide(tmp_path: Path) -> None:
    wheel = tmp_path / "cayu.whl"
    names = _valid_wheel_names()
    names.remove("cayu/guides/application-anatomy.md")
    _write_wheel(wheel, names)
    with pytest.raises(ValueError, match=r"missing required wheel files: .*application-anatomy"):
        validate_wheel(wheel)


@pytest.mark.parametrize(
    ("kind", "metadata_name"),
    [("wheel", f"{_WHEEL_DIST_INFO}/METADATA"), ("sdist", "PKG-INFO")],
)
def test_release_metadata_rejects_relative_local_document_links(
    tmp_path: Path,
    kind: str,
    metadata_name: str,
) -> None:
    metadata = (
        _core_metadata() + "Description-Content-Type: text/markdown\n\n"
        "See [runtime contracts](docs/runtime-contracts.md).\n"
    )
    if kind == "wheel":
        archive = tmp_path / "cayu.whl"
        _write_wheel(
            archive,
            _valid_wheel_names(),
            contents_by_name={metadata_name: metadata},
        )
        validator = validate_wheel
    else:
        archive = tmp_path / "cayu.tar.gz"
        _write_sdist(archive, contents_by_name={metadata_name: metadata})
        validator = validate_sdist
    with pytest.raises(ValueError, match="relative local-document link"):
        validator(archive)


def test_project_metadata_names_the_published_niche() -> None:
    artifact_validator["_validate_publication_metadata"](
        _core_metadata().encode(),
        archive=Path("pyproject.toml"),
        member_name="[project]",
    )


def _without_list_item(field: str, item: str):
    def remove(project: dict[str, Any]) -> None:
        project[field] = [value for value in project[field] if value != item]

    return remove


def _without_url(label: str):
    def remove(project: dict[str, Any]) -> None:
        del project["urls"][label]

    return remove


def _without_development_status(project: dict[str, Any]) -> None:
    project["classifiers"] = [
        classifier
        for classifier in project["classifiers"]
        if not classifier.startswith("Development Status :: ")
    ]


def _with_previous_summary(project: dict[str, Any]) -> None:
    project["description"] = (
        "Cayu is an open-source Python framework for building and running "
        "domain-specific long-horizon agents, with a durable runtime built in."
    )


def _with_readme_documentation(project: dict[str, Any]) -> None:
    project["urls"]["Documentation"] = "https://github.com/cayu-dev/cayu#readme"


_PUBLICATION_METADATA_DAMAGE = [
    pytest.param(_with_previous_summary, "summary", id="summary"),
    pytest.param(_without_development_status, "Development Status", id="development-status"),
    pytest.param(_with_readme_documentation, "Documentation", id="documentation-readme"),
    *(
        pytest.param(_without_list_item("classifiers", classifier), classifier, id=classifier)
        for classifier in artifact_validator["_PUBLICATION_CLASSIFIERS"]
    ),
    *(
        pytest.param(_without_list_item("keywords", keyword), keyword, id=f"keyword-{keyword}")
        for keyword in artifact_validator["_PUBLICATION_KEYWORDS"]
    ),
    *(
        pytest.param(_without_url(label), label, id=f"url-{label}")
        for label in artifact_validator["_PUBLICATION_PROJECT_URLS"]
    ),
]


@pytest.mark.parametrize(("damage", "reported"), _PUBLICATION_METADATA_DAMAGE)
def test_validate_wheel_rejects_missing_publication_metadata(
    tmp_path: Path, damage, reported: str
) -> None:
    project = copy.deepcopy(_PROJECT)
    damage(project)
    wheel = tmp_path / "cayu.whl"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={f"{_WHEEL_DIST_INFO}/METADATA": _core_metadata(project)},
    )
    with pytest.raises(ValueError, match="publication metadata") as error:
        validate_wheel(wheel)
    assert reported in str(error.value)


def test_validate_sdist_rejects_missing_publication_metadata(tmp_path: Path) -> None:
    project = copy.deepcopy(_PROJECT)
    _with_readme_documentation(project)
    sdist = tmp_path / "cayu.tar.gz"
    _write_sdist(sdist, contents_by_name={"PKG-INFO": _core_metadata(project)})
    with pytest.raises(
        ValueError, match="PKG-INFO publication metadata: project URL 'Documentation'"
    ):
        validate_sdist(sdist)


def test_validate_wheel_requires_provider_compatibility_guide(tmp_path: Path) -> None:
    wheel = tmp_path / "cayu.whl"
    names = _valid_wheel_names() | {"cayu/guides/providers.md"}
    names.remove("cayu/guides/providers.md")
    _write_wheel(wheel, names)

    with pytest.raises(ValueError, match=r"missing required wheel files: .*providers\.md"):
        validate_wheel(wheel)


@pytest.mark.parametrize("topic", ["durable-operations", "durable-service-tools"])
def test_validate_wheel_requires_durable_operations_guide(tmp_path: Path, topic: str) -> None:
    wheel = tmp_path / "cayu.whl"
    names = _valid_wheel_names()
    names.remove(f"cayu/guides/{topic}.md")
    _write_wheel(wheel, names)

    with pytest.raises(ValueError, match=rf"missing required wheel files: .*{topic}"):
        validate_wheel(wheel)


@pytest.mark.parametrize(
    ("member_name", "contents", "missing_contract"),
    [
        (
            "cayu/guides/tool-effects.md",
            "# Choosing a ToolEffect\n",
            "act-once recovery section",
        ),
        (
            "cayu/guides/durable-operations.md",
            "# Durable operations lifecycle\n",
            "act-once recovery cross-link",
        ),
    ],
)
def test_validate_wheel_requires_act_once_recovery_guidance(
    tmp_path: Path,
    member_name: str,
    contents: str,
    missing_contract: str,
) -> None:
    wheel = tmp_path / "cayu.whl"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={
            "cayu/guides/tool-effects.md": (
                "## Act-once recovery\n"
                "commit-then-raise outcome_unknown reconcile before any retry\n"
            ),
            "cayu/guides/durable-operations.md": ("cayu guide tool-effects#act-once-recovery\n"),
            member_name: contents,
        },
    )

    with pytest.raises(ValueError, match=missing_contract):
        validate_wheel(wheel)


@pytest.mark.parametrize(
    ("member_name", "contents", "missing_contract"),
    [
        (
            "src/cayu/guides/tool-effects.md",
            "# Choosing a ToolEffect\n",
            "act-once recovery section",
        ),
        (
            "src/cayu/guides/durable-operations.md",
            "# Durable operations lifecycle\n",
            "act-once recovery cross-link",
        ),
    ],
)
def test_validate_sdist_requires_act_once_recovery_guidance(
    tmp_path: Path,
    member_name: str,
    contents: str,
    missing_contract: str,
) -> None:
    sdist = tmp_path / "cayu.tar.gz"
    _write_sdist(
        sdist,
        contents_by_name={
            "src/cayu/guides/tool-effects.md": (
                "## Act-once recovery\n"
                "commit-then-raise outcome_unknown reconcile before any retry\n"
            ),
            "src/cayu/guides/durable-operations.md": (
                "cayu guide tool-effects#act-once-recovery\n"
            ),
            member_name: contents,
        },
    )

    with pytest.raises(ValueError, match=missing_contract):
        validate_sdist(sdist)


def test_validate_wheel_requires_sidecar_manifest(tmp_path: Path) -> None:
    wheel = tmp_path / "missing-sidecar.whl"
    names = _valid_wheel_names()
    names.remove(f"{artifact_validator['_WHEEL_SIDECAR_PREFIX']}/{_MANIFEST}")
    _write_wheel(wheel, names)
    with pytest.raises(ValueError, match="missing required wheel files"):
        validate_wheel(wheel)


def test_validate_wheel_requires_dashboard_source_bundle(tmp_path: Path) -> None:
    wheel = tmp_path / "missing-dashboard-source.whl"
    names = _valid_wheel_names()
    names.remove(_WHEEL_DASHBOARD_SOURCE)
    _write_wheel(wheel, names)

    with pytest.raises(ValueError, match="missing required dashboard source bundle"):
        validate_wheel(wheel)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cayu_version", "9.9.9", "dashboard source Cayu version mismatch"),
        ("server_contract_version", "999", "dashboard source server contract mismatch"),
    ],
)
def test_validate_wheel_rejects_dashboard_source_metadata_drift(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    wheel = tmp_path / f"dashboard-{field}-mismatch.whl"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={
            _WHEEL_DASHBOARD_SOURCE: _dashboard_bundle_with_manifest_value(field, value)
        },
    )

    with pytest.raises(ValueError, match=message):
        validate_wheel(wheel)


def test_validate_wheel_rejects_dashboard_source_compiled_asset_drift(tmp_path: Path) -> None:
    wheel = tmp_path / "dashboard-assets-mismatch.whl"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={"cayu/server/dashboard/index.html": "tampered\n"},
    )

    with pytest.raises(ValueError, match="does not match compiled dashboard assets"):
        validate_wheel(wheel)


def test_validate_release_artifacts_require_identical_dashboard_source_bundles(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="dashboard source bundle differs"):
        validate_dashboard_source_equivalence(
            tmp_path / "source.tar.gz",
            tmp_path / "wheel.whl",
            sdist_bundle=b"source",
            wheel_bundle=b"wheel",
        )


def test_validate_wheel_requires_dashboard_parts_package(tmp_path: Path) -> None:
    wheel = tmp_path / "missing-dashboard-parts.whl"
    names = _valid_wheel_names()
    names.remove(_WHEEL_DASHBOARD_PARTS)
    _write_wheel(wheel, names)

    with pytest.raises(ValueError, match="missing required dashboard parts package"):
        validate_wheel(wheel)


def _parts_with_version(version: str) -> bytes:
    output = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(_DASHBOARD_PARTS.read_bytes()), mode="r:gz") as source,
        tarfile.open(fileobj=output, mode="w:gz") as target,
    ):
        for member in source.getmembers():
            data = source.extractfile(member).read() if member.isfile() else b""  # type: ignore[union-attr]
            if member.name == "package/package.json":
                manifest = json.loads(data)
                data = json.dumps({**manifest, "version": version}).encode()
                member.size = len(data)
            target.addfile(member, io.BytesIO(data))
    return output.getvalue()


def test_validate_wheel_rejects_dashboard_parts_at_another_version(tmp_path: Path) -> None:
    wheel = tmp_path / "dashboard-parts-version.whl"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={_WHEEL_DASHBOARD_PARTS: _parts_with_version("9.9.9")},
    )

    with pytest.raises(ValueError, match="version '9.9.9', not Cayu's"):
        validate_wheel(wheel)


def test_validate_wheel_rejects_a_second_dashboard_parts_package(tmp_path: Path) -> None:
    wheel = tmp_path / "dashboard-parts-two.whl"
    stale = "cayu/data/dashboard_parts/cayu-dashboard-parts-0.0.1.tgz"
    _write_wheel(wheel, _valid_wheel_names() | {stale})

    with pytest.raises(ValueError, match="expected exactly dashboard parts package"):
        validate_wheel(wheel)


def test_validate_release_artifacts_require_identical_dashboard_parts(tmp_path: Path) -> None:
    sdist = tmp_path / f"cayu-{_VERSION}.tar.gz"
    wheel = tmp_path / f"cayu-{_VERSION}-py3-none-any.whl"
    _write_sdist(sdist)
    _write_wheel(wheel, _valid_wheel_names())
    validate_dashboard_parts_equivalence(sdist, wheel)

    with pytest.raises(ValueError, match="dashboard parts package differs"):
        validate_dashboard_parts_equivalence(
            sdist, wheel, sdist_parts=b"source", wheel_parts=b"wheel"
        )


def test_validate_wheel_rejects_manifest_inventory_and_digest_mismatches(tmp_path: Path) -> None:
    prefix = artifact_validator["_WHEEL_SIDECAR_PREFIX"]
    for suffix, content, message in (
        ("unexpected.txt", b"unexpected", "unexpected files"),
        ("app.py", b"corrupt", "size mismatch"),
    ):
        wheel = tmp_path / f"{suffix.replace('/', '-')}.whl"
        names = _valid_wheel_names() | {f"{prefix}/{suffix}"}
        sidecar = _canonical_sidecar()
        sidecar[suffix] = content
        _write_wheel(wheel, names, sidecar=sidecar)
        with pytest.raises(ValueError, match=message):
            validate_wheel(wheel)


def test_validate_release_artifacts_accept_manifest_driven_nested_files_and_zip_dirs(
    tmp_path: Path,
) -> None:
    sidecar = _sidecar_with_nested_file()
    sdist = tmp_path / "cayu.tar.gz"
    wheel = tmp_path / "cayu.whl"
    _write_sdist(sdist, sidecar=sidecar)
    names = _valid_wheel_names(sidecar) | {
        f"{artifact_validator['_WHEEL_SIDECAR_PREFIX']}/support/"
    }
    _write_wheel(wheel, names, sidecar=sidecar)
    source_contents = validate_sdist(sdist)
    validate_sidecar_equivalence(sdist, wheel)
    validate_dashboard_source_equivalence(sdist, wheel)
    assert source_contents.sidecar["support/nested.txt"] == b"nested\n"


def test_validate_sidecar_manifest_version_must_match_package_metadata(tmp_path: Path) -> None:
    wheel = tmp_path / "version-mismatch.whl"
    sidecar = _canonical_sidecar()
    manifest = json.loads(sidecar[_MANIFEST])
    manifest["cayu_version"] = "9.9.9"
    sidecar[_MANIFEST] = json.dumps(manifest).encode()
    _write_wheel(wheel, _valid_wheel_names(sidecar), sidecar=sidecar)
    with pytest.raises(ValueError, match="Cayu version mismatch"):
        validate_wheel(wheel)


def test_validate_wheel_rejects_sidecar_symlinks(tmp_path: Path) -> None:
    wheel = tmp_path / "linked.whl"
    linked_name = f"{artifact_validator['_WHEEL_SIDECAR_PREFIX']}/supervisor.py"
    _write_wheel(wheel, _valid_wheel_names(), symlink_name=linked_name)
    with pytest.raises(ValueError, match=r"wheel must not contain links: .*supervisor\.py"):
        validate_wheel(wheel)


def test_validate_sdist_rejects_other_examples(tmp_path: Path) -> None:
    sdist = tmp_path / "unexpected.tar.gz"
    _write_sdist(sdist, additional_names={"examples/aws/unrelated.py"})
    with pytest.raises(ValueError, match="unexpected source-distribution path"):
        validate_sdist(sdist)


def test_validate_release_artifacts_require_identical_sidecar_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="packaged sidecar differs.*app.py"):
        validate_sidecar_equivalence(
            tmp_path / "source.tar.gz",
            tmp_path / "wheel.whl",
            sdist_contents={"app.py": b"source"},
            wheel_contents={"app.py": b"wheel"},
        )


@pytest.mark.parametrize(
    "required_name",
    ["cayu/guides/tool-effects.md", "cayu/server/dashboard/THIRD_PARTY_LICENSES.md"],
)
def test_validate_wheel_requires_publication_files(tmp_path: Path, required_name: str) -> None:
    wheel = tmp_path / "missing.whl"
    names = _valid_wheel_names()
    names.remove(required_name)
    _write_wheel(wheel, names)
    with pytest.raises(ValueError, match="missing required wheel files"):
        validate_wheel(wheel)


def test_validate_wheel_rejects_incomplete_third_party_license_inventory(tmp_path: Path) -> None:
    wheel = tmp_path / "licenses.whl"
    _write_wheel(wheel, _valid_wheel_names(), third_party_notice="MIT")
    with pytest.raises(ValueError, match="third-party license inventory is incomplete"):
        validate_wheel(wheel)


def test_validate_wheel_rejects_non_public_identifiers(tmp_path: Path) -> None:
    wheel = tmp_path / "non-public.whl"
    private_organization = "vertex" + "kg"
    _write_wheel(
        wheel,
        _valid_wheel_names(),
        contents_by_name={"cayu/__init__.py": f'OWNER = "{private_organization}"\n'},
    )
    with pytest.raises(ValueError, match="non-public identifier included in cayu/__init__.py"):
        validate_wheel(wheel)


def test_validate_sdist_rejects_non_public_identifiers_case_insensitively(
    tmp_path: Path,
) -> None:
    sdist = tmp_path / "non-public.tar.gz"
    internal_application = ("lane" + "-" + "agent").upper()
    _write_sdist(sdist, contents_by_name={"README.md": internal_application})
    with pytest.raises(ValueError, match="non-public identifier included"):
        validate_sdist(sdist)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_validate_archives_reject_non_public_identifiers_in_member_paths(
    tmp_path: Path,
    kind: str,
) -> None:
    identifier = "vertex" + "kg"
    if kind == "wheel":
        archive = tmp_path / "non-public.whl"
        _write_wheel(archive, _valid_wheel_names() | {f"cayu/{identifier}.py"})
        validator = validate_wheel
    else:
        archive = tmp_path / "non-public.tar.gz"
        _write_sdist(archive, additional_names={f"src/cayu/{identifier}.py"})
        validator = validate_sdist
    with pytest.raises(ValueError, match="non-public identifier included in archive path"):
        validator(archive)


def test_validate_sdist_rejects_tests_tree(tmp_path: Path) -> None:
    sdist = tmp_path / "tests-tree.tar.gz"
    _write_sdist(sdist, additional_names={"tests/test_leaked.py"})
    with pytest.raises(ValueError, match="unexpected source-distribution path: tests"):
        validate_sdist(sdist)


def test_validate_wheel_rejects_unexpected_top_level_paths(tmp_path: Path) -> None:
    wheel = tmp_path / "top-level.whl"
    _write_wheel(wheel, _valid_wheel_names() | {"tests/test_leaked.py"})
    with pytest.raises(ValueError, match="unexpected wheel top-level paths: tests"):
        validate_wheel(wheel)


def test_validate_wheel_rejects_duplicate_member_paths(tmp_path: Path) -> None:
    wheel = tmp_path / "duplicate.whl"
    _write_wheel(wheel, _valid_wheel_names())
    with (
        zipfile.ZipFile(wheel, "a") as archive,
        pytest.warns(UserWarning, match="Duplicate name"),
    ):
        archive.writestr("cayu/__init__.py", b"duplicate")

    with pytest.raises(ValueError, match="duplicate member paths"):
        validate_wheel(wheel)


def test_sidecar_manifest_generator_detects_and_repairs_stale_manifest(
    tmp_path: Path,
) -> None:
    generator = runpy.run_path(str(_ROOT / "scripts" / "generate_sidecar_manifest.py"))
    source = tmp_path / "sidecar"
    shutil.copytree(_SIDECAR_SOURCE, source)
    generator["main"].__globals__["SOURCE_ROOT"] = source
    (source / "nested").mkdir()
    (source / "nested" / "new.txt").write_text("new\n", encoding="utf-8")

    assert generator["main"](["--check"]) == 1
    assert generator["main"]([]) == 0
    assert generator["main"](["--check"]) == 0


@pytest.mark.parametrize(
    "name",
    ["cayu/sessions/base.py", "cayu/tools/__init__.pyi", "cayu/_exports.py", "cayu/py.typed"],
)
def test_release_wheel_requires_complete_concept_layout(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "cayu.whl"
    _write_wheel(archive, _valid_wheel_names() - {name})
    with pytest.raises(ValueError, match="missing required wheel files"):
        artifact_validator["validate_wheel"](archive)


@pytest.mark.parametrize("name", ["cayu/runtime/app.py", "cayu/core/tools.pyi", "cayu/memory.py"])
def test_release_wheel_rejects_removed_module_aliases(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "cayu.whl"
    _write_wheel(archive, _valid_wheel_names() | {name})
    with pytest.raises(ValueError, match="removed public module paths"):
        artifact_validator["validate_wheel"](archive)


@pytest.mark.parametrize(
    "name", ["src/cayu/runtime/app.py", "src/cayu/core/tools.pyi", "src/cayu/testing.py"]
)
def test_release_sdist_rejects_removed_module_aliases(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "cayu.tar.gz"
    _write_sdist(archive, additional_names={name})
    with pytest.raises(ValueError, match="removed public module paths"):
        validate_sdist(archive)
