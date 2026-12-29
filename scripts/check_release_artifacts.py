"""Validate Cayu source and wheel archives before publication."""

from __future__ import annotations

import argparse
import json
import re
import stat
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from typing import Never

from cayu._dashboard_artifacts import (
    BUNDLE_PACKAGE_ROOT,
    COMPILED_PACKAGE_ROOT,
    COMPILED_REQUIRED_FILES,
    PARTS_PACKAGE_ROOT,
    parts_tarball_name,
    source_bundle_name,
    validate_parts_tarball,
)
from cayu._server_contract_version import SERVER_CONTRACT_VERSION
from cayu.cli.dashboard import (
    DashboardSourceError,
    contents_digest,
    validate_dashboard_source_bundle,
)
from cayu.cli.guide import _GUIDES
from cayu.cli.lambda_microvm import _SidecarArtifactError, _validate_artifact_contents

_ROOT = Path(__file__).resolve().parents[1]
_PUBLIC_MOVES = json.loads((_ROOT / "docs/public-api-migration.json").read_text())
_PUBLIC_PACKAGES = json.loads((_ROOT / "docs/public-api-packages.json").read_text())
_PUBLIC_LAYOUT_REQUIRED = {
    "cayu/py.typed",
    *(module.replace(".", "/") + ".py" for module in _PUBLIC_MOVES.values()),
    *(
        package.replace(".", "/") + "/" + name
        for package in _PUBLIC_PACKAGES
        for name in ("__init__.py", "__init__.pyi", "_exports.py")
    ),
}
_REMOVED_LAYOUT_PATHS = {
    *(module.replace(".", "/") + suffix for module in _PUBLIC_MOVES for suffix in (".py", ".pyi")),
    "cayu/core/__init__.py",
    "cayu/core/__init__.pyi",
    "cayu/core/_exports.py",
}

_SIDECAR_MANIFEST = "cayu-lambda-microvm-sidecar-manifest.json"
_SDIST_SIDECAR_PREFIX = "examples/aws/lambda_microvm_sidecar"
_WHEEL_SIDECAR_PREFIX = "cayu/data/lambda_microvm_sidecar"
_SDIST_DASHBOARD_SOURCE_PREFIX = f"src/cayu/{BUNDLE_PACKAGE_ROOT}"
_WHEEL_DASHBOARD_SOURCE_PREFIX = f"cayu/{BUNDLE_PACKAGE_ROOT}"
_SDIST_DASHBOARD_PARTS_PREFIX = f"src/cayu/{PARTS_PACKAGE_ROOT}"
_WHEEL_DASHBOARD_PARTS_PREFIX = f"cayu/{PARTS_PACKAGE_ROOT}"
_GUIDE_FILES = {filename for filename, _description in _GUIDES.values()}
_EXCLUDED_DOC_FILES = {"release-notes.md"}
_DOC_FILES = {
    *(path.name for path in (_ROOT / "docs").glob("*.md") if path.name not in _EXCLUDED_DOC_FILES),
    *(f"recipes/{path.name}" for path in (_ROOT / "docs" / "recipes").glob("*.md")),
}
_SDIST_REQUIRED = {
    *{"src/" + name for name in _PUBLIC_LAYOUT_REQUIRED},
    "LICENSE",
    "NOTICE",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
    *{f"docs/{name}" for name in _DOC_FILES},
    "src/cayu/__init__.py",
    "src/cayu/examples/__init__.py",
    "src/cayu/examples/order_support.py",
    "src/cayu/data/__init__.py",
    "src/cayu/data/default_model_catalog.json",
    "src/cayu/data/default_price_book.json",
    "src/cayu/data/public_api_imports.json",
    "src/cayu/data/sqlite_schema.json",
    *{f"src/cayu/guides/{filename}" for filename in _GUIDE_FILES},
    "src/cayu/server/browser_client/client.js",
    "src/cayu/server/browser_client/client.d.ts",
    *{f"src/cayu/{COMPILED_PACKAGE_ROOT}/{name}" for name in COMPILED_REQUIRED_FILES},
    f"{_SDIST_SIDECAR_PREFIX}/{_SIDECAR_MANIFEST}",
}
_SDIST_ALLOWED_ROOTS = {
    ".gitignore",
    "LICENSE",
    "NOTICE",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
}
_SDIST_ALLOWED_TREES = {"src"}
_WHEEL_REQUIRED = {
    *_PUBLIC_LAYOUT_REQUIRED,
    "cayu/__init__.py",
    "cayu/cli/_targets.py",
    "cayu/cli/__init__.py",
    "cayu/cli/console.py",
    *{f"cayu/docs/{name}" for name in _DOC_FILES},
    "cayu/examples/__init__.py",
    "cayu/examples/order_support.py",
    "cayu/data/__init__.py",
    "cayu/data/default_model_catalog.json",
    "cayu/data/default_price_book.json",
    "cayu/data/public_api_imports.json",
    "cayu/data/sqlite_schema.json",
    *{f"cayu/guides/{filename}" for filename in _GUIDE_FILES},
    "cayu/server/browser_client/client.js",
    "cayu/server/browser_client/client.d.ts",
    *{f"cayu/{COMPILED_PACKAGE_ROOT}/{name}" for name in COMPILED_REQUIRED_FILES},
    f"{_WHEEL_SIDECAR_PREFIX}/{_SIDECAR_MANIFEST}",
}
_THIRD_PARTY_LICENSE_MARKERS = {
    "## @base-ui/react -",
    "## class-variance-authority -",
    "## lucide-react -",
    "## react -",
    "## shadcn/ui registry source (MIT)",
    "## tailwindcss -",
    "## tw-animate-css -",
}
_ACT_ONCE_GUIDANCE_MARKERS = {
    "tool-effects.md": (
        b"## Act-once recovery",
        b"commit-then-raise",
        b"outcome_unknown",
        b"reconcile before any retry",
    ),
    "durable-operations.md": (b"cayu guide tool-effects#act-once-recovery",),
}
# PyPI is often the first page people and coding agents read about Cayu, so a
# release must keep the summary, classifiers, keywords and links that describe it.
_PUBLICATION_SUMMARY = (
    "Python runtime for long-running agents: durable sessions that survive restarts, "
    "human approval before side effects, spend caps, multi-agent collaboration, "
    "and Claude Code or Codex runs recorded as sessions."
)
_PUBLICATION_CLASSIFIERS = (
    "Framework :: AsyncIO",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: Apache Software License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Software Development :: Libraries :: Application Frameworks",
    "Typing :: Typed",
)
_DEVELOPMENT_STATUS_PREFIX = "Development Status :: "
_PUBLICATION_KEYWORDS = (
    "agents",
    "ai-agents",
    "llm",
    "durable-execution",
    "long-running",
    "human-in-the-loop",
    "approvals",
    "budgets",
    "spend-limits",
    "multi-agent",
    "workflow",
    "claude-code",
    "codex",
    "coding-agents",
)
_PUBLICATION_PROJECT_URLS = {
    "Homepage": "https://cayu.dev",
    "Repository": "https://github.com/cayu-dev/cayu",
    "Documentation": "https://cayu.dev/docs",
    "Issues": "https://github.com/cayu-dev/cayu/issues",
    "Changelog": "https://github.com/cayu-dev/cayu/blob/main/docs/release-notes.md",
}
_FORBIDDEN_PARTS = {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv", "dist"}
_NON_PUBLIC_IDENTIFIERS = (
    b"vertex" + b"kg",
    b"lane" + b"-" + b"agent",
)


@dataclass(frozen=True)
class ValidatedReleaseContents:
    sidecar: dict[str, bytes]
    dashboard_bundle: bytes
    dashboard_parts: bytes
    docs: dict[str, bytes]


def _is_allowed_doc_member(parts: tuple[str, ...], *, is_file: bool) -> bool:
    if not parts:
        return not is_file
    if len(parts) == 1:
        if parts[0] == "recipes" and not is_file:
            return True
        return is_file and parts[0].endswith(".md") and parts[0] not in _EXCLUDED_DOC_FILES
    if len(parts) == 2 and parts[0] == "recipes":
        return is_file and parts[1].endswith(".md")
    return False


def _fail(message: str) -> Never:
    raise ValueError(message)


def _validate_public_layout(names: set[str], *, archive: Path, prefix: str) -> None:
    removed = sorted(names & {prefix + name for name in _REMOVED_LAYOUT_PATHS})
    if removed:
        _fail(f"{archive}: removed public module paths included: {', '.join(removed)}")


def _validate_safe_path(name: str, *, archive: Path) -> PurePosixPath:
    try:
        normalized_name = name.casefold().encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{archive}: archive path is not valid UTF-8: {name!r}") from exc
    if any(identifier in normalized_name for identifier in _NON_PUBLIC_IDENTIFIERS):
        _fail(f"{archive}: non-public identifier included in archive path: {name}")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        _fail(f"{archive}: unsafe archive path: {name}")
    if _FORBIDDEN_PARTS.intersection(path.parts):
        _fail(f"{archive}: forbidden build-local path: {name}")
    if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
        _fail(f"{archive}: generated Python cache included: {name}")
    return path


def _validate_unique_paths(paths: list[PurePosixPath], *, archive: Path) -> None:
    normalized = [str(path) for path in paths]
    if len(normalized) != len(set(normalized)):
        _fail(f"{archive}: archive contains duplicate member paths")
    casefolded = [name.casefold() for name in normalized]
    if len(casefolded) != len(set(casefolded)):
        _fail(f"{archive}: archive contains case-colliding member paths")


def _validate_third_party_licenses(contents: bytes, *, archive: Path) -> None:
    try:
        notice = contents.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{archive}: third-party license inventory is not UTF-8") from exc
    missing = sorted(marker for marker in _THIRD_PARTY_LICENSE_MARKERS if marker not in notice)
    if missing:
        _fail(f"{archive}: third-party license inventory is incomplete: {', '.join(missing)}")


def _validate_publication_contents(
    contents: bytes,
    *,
    archive: Path,
    member_name: str,
) -> None:
    normalized = contents.lower()
    if any(identifier in normalized for identifier in _NON_PUBLIC_IDENTIFIERS):
        _fail(f"{archive}: non-public identifier included in {member_name}")


def _validate_act_once_guidance(
    contents_by_name: dict[str, bytes],
    *,
    archive: Path,
    guide_prefix: str,
) -> None:
    labels = {
        "tool-effects.md": "act-once recovery section",
        "durable-operations.md": "act-once recovery cross-link",
    }
    for guide_name, markers in _ACT_ONCE_GUIDANCE_MARKERS.items():
        member_name = f"{guide_prefix}/{guide_name}"
        contents = contents_by_name[member_name]
        missing = [marker.decode("ascii") for marker in markers if marker not in contents]
        if missing:
            _fail(
                f"{archive}: {labels[guide_name]} is missing required content: {', '.join(missing)}"
            )


def _metadata_version(contents: bytes, *, archive: Path, member_name: str) -> str:
    version = BytesParser().parsebytes(contents).get("Version")
    if version is None or not version.strip():
        _fail(f"{archive}: {member_name} has no package version")
    return version.strip()


def _validate_metadata_document_links(contents: bytes, *, archive: Path, member_name: str) -> None:
    description = BytesParser().parsebytes(contents).get_payload()
    if not isinstance(description, str):
        return
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", description):
        destination = match.group(1).strip().strip("<>")
        path = destination.split("#", 1)[0].split("?", 1)[0]
        if (
            path
            and "://" not in path
            and not path.startswith(("#", "mailto:"))
            and path.casefold().endswith(".md")
        ):
            _fail(f"{archive}: {member_name} contains relative local-document link: {destination}")


def _validate_publication_metadata(contents: bytes, *, archive: Path, member_name: str) -> None:
    metadata = BytesParser().parsebytes(contents)
    problems: list[str] = []
    summary = metadata.get("Summary")
    if summary is None or summary.strip() != _PUBLICATION_SUMMARY:
        problems.append(f"summary is {summary!r}, expected {_PUBLICATION_SUMMARY!r}")
    classifiers = {value.strip() for value in metadata.get_all("Classifier") or ()}
    problems.extend(
        f"missing classifier {classifier!r}"
        for classifier in _PUBLICATION_CLASSIFIERS
        if classifier not in classifiers
    )
    statuses = sorted(
        value for value in classifiers if value.startswith(_DEVELOPMENT_STATUS_PREFIX)
    )
    if len(statuses) != 1:
        problems.append(f"expected exactly one Development Status classifier, found {statuses}")
    keywords = {
        keyword.strip()
        for value in metadata.get_all("Keywords") or ()
        for keyword in value.split(",")
    }
    problems.extend(
        f"missing keyword {keyword!r}"
        for keyword in _PUBLICATION_KEYWORDS
        if keyword not in keywords
    )
    project_urls: dict[str, str] = {}
    for value in metadata.get_all("Project-URL") or ():
        label, _separator, url = value.partition(",")
        project_urls[label.strip()] = url.strip()
    for label, url in _PUBLICATION_PROJECT_URLS.items():
        if project_urls.get(label) != url:
            problems.append(
                f"project URL {label!r} is {project_urls.get(label)!r}, expected {url!r}"
            )
    if problems:
        _fail(f"{archive}: {member_name} publication metadata: {'; '.join(problems)}")


def _validate_sidecar(
    contents: dict[str, bytes],
    *,
    archive: Path,
    package_version: str,
) -> dict[str, bytes]:
    try:
        artifact = _validate_artifact_contents(
            contents,
            expected_cayu_version=package_version,
        )
    except _SidecarArtifactError as exc:
        raise ValueError(f"{archive}: invalid sidecar artifact: {exc}") from exc
    return artifact.contents


def validate_sdist(archive: Path) -> ValidatedReleaseContents:
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        if not members:
            _fail(f"{archive}: source distribution is empty")
        if any(member.issym() or member.islnk() for member in members):
            _fail(f"{archive}: source distribution must not contain links")

        paths = [_validate_safe_path(member.name, archive=archive) for member in members]
        _validate_unique_paths(paths, archive=archive)
        roots = {path.parts[0] for path in paths if path.parts}
        if len(roots) != 1:
            _fail(f"{archive}: expected one source-distribution root, found {sorted(roots)}")
        root = next(iter(roots))
        relative_names: set[str] = set()
        contents_by_relative_name: dict[str, bytes] = {}
        for member, path in zip(members, paths, strict=True):
            relative = path.relative_to(root)
            if not relative.parts:
                continue
            relative_name = str(relative)
            relative_names.add(relative_name)
            top = relative.parts[0]
            if top == "examples":
                if relative.parts[:3] != ("examples", "aws", "lambda_microvm_sidecar"):
                    _fail(f"{archive}: unexpected source-distribution path: {relative}")
            elif top == "docs":
                if not _is_allowed_doc_member(relative.parts[1:], is_file=member.isfile()):
                    _fail(f"{archive}: unexpected source-distribution path: {relative}")
            elif top not in _SDIST_ALLOWED_ROOTS and top not in _SDIST_ALLOWED_TREES:
                _fail(f"{archive}: unexpected source-distribution path: {relative}")
            if not member.isfile():
                continue
            extracted = source.extractfile(member)
            if extracted is None:
                _fail(f"{archive}: could not read archive member {member.name}")
            content = extracted.read()
            contents_by_relative_name[relative_name] = content
            _validate_publication_contents(content, archive=archive, member_name=member.name)

    _validate_public_layout(relative_names, archive=archive, prefix="src/")
    missing = sorted(_SDIST_REQUIRED - relative_names)
    if missing:
        _fail(f"{archive}: missing required source files: {', '.join(missing)}")
    _validate_act_once_guidance(
        contents_by_relative_name,
        archive=archive,
        guide_prefix="src/cayu/guides",
    )
    notice_name = f"src/cayu/{COMPILED_PACKAGE_ROOT}/THIRD_PARTY_LICENSES.md"
    _validate_third_party_licenses(contents_by_relative_name[notice_name], archive=archive)
    package_version = _metadata_version(
        contents_by_relative_name["PKG-INFO"], archive=archive, member_name="PKG-INFO"
    )
    _validate_metadata_document_links(
        contents_by_relative_name["PKG-INFO"], archive=archive, member_name="PKG-INFO"
    )
    _validate_publication_metadata(
        contents_by_relative_name["PKG-INFO"], archive=archive, member_name="PKG-INFO"
    )
    prefix = f"{_SDIST_SIDECAR_PREFIX}/"
    sidecar_contents = {
        name.removeprefix(prefix): content
        for name, content in contents_by_relative_name.items()
        if name.startswith(prefix)
    }
    sidecar = _validate_sidecar(
        sidecar_contents,
        archive=archive,
        package_version=package_version,
    )
    dashboard_bundle = _validate_dashboard_source(
        contents_by_relative_name,
        archive=archive,
        package_version=package_version,
        bundle_prefix=_SDIST_DASHBOARD_SOURCE_PREFIX,
        compiled_prefix=f"src/cayu/{COMPILED_PACKAGE_ROOT}",
    )
    dashboard_parts = _validate_dashboard_parts(
        contents_by_relative_name,
        archive=archive,
        package_version=package_version,
        prefix=_SDIST_DASHBOARD_PARTS_PREFIX,
    )
    docs = {
        name.removeprefix("docs/"): content
        for name, content in contents_by_relative_name.items()
        if name.startswith("docs/")
    }
    return ValidatedReleaseContents(
        sidecar=sidecar,
        dashboard_bundle=dashboard_bundle,
        dashboard_parts=dashboard_parts,
        docs=docs,
    )


def validate_wheel(archive: Path) -> ValidatedReleaseContents:
    with zipfile.ZipFile(archive) as wheel:
        members = wheel.infolist()
        if not members:
            _fail(f"{archive}: wheel is empty")
        links = [
            member.filename
            for member in members
            if member.create_system == 3 and stat.S_ISLNK((member.external_attr >> 16) & 0xFFFF)
        ]
        if links:
            _fail(f"{archive}: wheel must not contain links: {', '.join(sorted(links))}")
        paths = [_validate_safe_path(member.filename, archive=archive) for member in members]
        _validate_unique_paths(paths, archive=archive)
        name_set = {str(path) for path in paths}
        file_contents: dict[str, bytes] = {}
        for member, path in zip(members, paths, strict=True):
            if path.parts[:2] == ("cayu", "docs") and not _is_allowed_doc_member(
                path.parts[2:], is_file=not member.is_dir()
            ):
                _fail(f"{archive}: unexpected packaged documentation path: {path}")
            if member.is_dir():
                continue
            content = wheel.read(member)
            file_contents[member.filename] = content
            _validate_publication_contents(
                content,
                archive=archive,
                member_name=member.filename,
            )

    _validate_public_layout(name_set, archive=archive, prefix="")
    missing = sorted(_WHEEL_REQUIRED - name_set)
    if missing:
        _fail(f"{archive}: missing required wheel files: {', '.join(missing)}")
    _validate_act_once_guidance(
        file_contents,
        archive=archive,
        guide_prefix="cayu/guides",
    )
    _validate_third_party_licenses(
        file_contents[f"cayu/{COMPILED_PACKAGE_ROOT}/THIRD_PARTY_LICENSES.md"], archive=archive
    )
    if not any(
        name.startswith(f"cayu/{COMPILED_PACKAGE_ROOT}/assets/") and name.endswith(".js")
        for name in name_set
    ):
        _fail(f"{archive}: packaged dashboard JavaScript is missing")
    if not any(
        name.startswith(f"cayu/{COMPILED_PACKAGE_ROOT}/assets/") and name.endswith(".css")
        for name in name_set
    ):
        _fail(f"{archive}: packaged dashboard CSS is missing")

    dist_info = {path.parts[0] for path in paths if path.parts[0].endswith(".dist-info")}
    if len(dist_info) != 1:
        _fail(f"{archive}: expected one .dist-info directory, found {sorted(dist_info)}")
    metadata_root = next(iter(dist_info))
    top_level = {path.parts[0] for path in paths if path.parts}
    unexpected = sorted(top_level - {"cayu", metadata_root})
    if unexpected:
        _fail(f"{archive}: unexpected wheel top-level paths: {', '.join(unexpected)}")
    metadata_required = {
        f"{metadata_root}/METADATA",
        f"{metadata_root}/RECORD",
        f"{metadata_root}/WHEEL",
        f"{metadata_root}/entry_points.txt",
        f"{metadata_root}/licenses/LICENSE",
        f"{metadata_root}/licenses/NOTICE",
    }
    missing_metadata = sorted(metadata_required - name_set)
    if missing_metadata:
        _fail(f"{archive}: missing wheel metadata: {', '.join(missing_metadata)}")

    metadata_name = f"{metadata_root}/METADATA"
    package_version = _metadata_version(
        file_contents[metadata_name], archive=archive, member_name=metadata_name
    )
    _validate_metadata_document_links(
        file_contents[metadata_name], archive=archive, member_name=metadata_name
    )
    _validate_publication_metadata(
        file_contents[metadata_name], archive=archive, member_name=metadata_name
    )
    prefix = f"{_WHEEL_SIDECAR_PREFIX}/"
    sidecar_contents = {
        name.removeprefix(prefix): content
        for name, content in file_contents.items()
        if name.startswith(prefix)
    }
    sidecar = _validate_sidecar(
        sidecar_contents,
        archive=archive,
        package_version=package_version,
    )
    dashboard_bundle = _validate_dashboard_source(
        file_contents,
        archive=archive,
        package_version=package_version,
        bundle_prefix=_WHEEL_DASHBOARD_SOURCE_PREFIX,
        compiled_prefix=f"cayu/{COMPILED_PACKAGE_ROOT}",
    )
    dashboard_parts = _validate_dashboard_parts(
        file_contents,
        archive=archive,
        package_version=package_version,
        prefix=_WHEEL_DASHBOARD_PARTS_PREFIX,
    )
    docs = {
        name.removeprefix("cayu/docs/"): content
        for name, content in file_contents.items()
        if name.startswith("cayu/docs/")
    }
    return ValidatedReleaseContents(
        sidecar=sidecar,
        dashboard_bundle=dashboard_bundle,
        dashboard_parts=dashboard_parts,
        docs=docs,
    )


def validate_dashboard_build(
    compiled: dict[str, bytes],
    bundle: bytes,
    *,
    package_version: str,
) -> None:
    """Apply the release checks to a staged dashboard before publishing it."""
    label = Path(COMPILED_PACKAGE_ROOT)
    missing = sorted(COMPILED_REQUIRED_FILES - compiled.keys())
    if missing:
        _fail(f"{label}: missing required dashboard files: {', '.join(missing)}")
    _validate_third_party_licenses(compiled["THIRD_PARTY_LICENSES.md"], archive=label)
    _validate_dashboard_source(
        {
            **{f"{COMPILED_PACKAGE_ROOT}/{name}": content for name, content in compiled.items()},
            f"{BUNDLE_PACKAGE_ROOT}/{source_bundle_name(package_version)}": bundle,
        },
        archive=label,
        package_version=package_version,
        bundle_prefix=BUNDLE_PACKAGE_ROOT,
        compiled_prefix=COMPILED_PACKAGE_ROOT,
    )


def _validate_dashboard_source(
    archive_contents: dict[str, bytes],
    *,
    archive: Path,
    package_version: str,
    bundle_prefix: str,
    compiled_prefix: str,
) -> bytes:
    expected_name = f"{bundle_prefix}/{source_bundle_name(package_version)}"
    bundle_names = sorted(
        name
        for name in archive_contents
        if name.startswith(f"{bundle_prefix}/") and name.endswith(".zip")
    )
    if not bundle_names:
        _fail(f"{archive}: missing required dashboard source bundle: {expected_name}")
    if bundle_names != [expected_name]:
        _fail(
            f"{archive}: expected exactly dashboard source bundle {expected_name}, "
            f"found {', '.join(bundle_names)}"
        )
    bundle = archive_contents[expected_name]
    try:
        artifact = validate_dashboard_source_bundle(
            bundle,
            expected_cayu_version=package_version,
            expected_server_contract_version=SERVER_CONTRACT_VERSION,
        )
    except DashboardSourceError as exc:
        raise ValueError(f"{archive}: invalid dashboard source bundle: {exc}") from exc

    compiled_prefix = f"{compiled_prefix}/"
    compiled_contents = {
        name.removeprefix(compiled_prefix): content
        for name, content in archive_contents.items()
        if name.startswith(compiled_prefix)
    }
    compiled_digest = contents_digest(compiled_contents)
    if compiled_digest != artifact.manifest.compiled_dashboard_digest:
        _fail(
            f"{archive}: dashboard source bundle does not match compiled dashboard assets: "
            f"expected {artifact.manifest.compiled_dashboard_digest}, found {compiled_digest}"
        )
    return bundle


def _validate_dashboard_parts(
    archive_contents: dict[str, bytes],
    *,
    archive: Path,
    package_version: str,
    prefix: str,
) -> bytes:
    """Exactly the @cayu-tech/dashboard-parts tarball at the package's version."""
    expected_name = f"{prefix}/{parts_tarball_name(package_version)}"
    found = sorted(name for name in archive_contents if name.startswith(f"{prefix}/"))
    if not found:
        _fail(f"{archive}: missing required dashboard parts package: {expected_name}")
    if found != [expected_name]:
        _fail(
            f"{archive}: expected exactly dashboard parts package {expected_name}, "
            f"found {', '.join(found)}"
        )
    tarball = archive_contents[expected_name]
    try:
        validate_parts_tarball(tarball, cayu_version=package_version)
    except ValueError as exc:
        raise ValueError(f"{archive}: invalid dashboard parts package: {exc}") from exc
    return tarball


def validate_sidecar_equivalence(
    sdist: Path,
    wheel: Path,
    *,
    sdist_contents: dict[str, bytes] | None = None,
    wheel_contents: dict[str, bytes] | None = None,
) -> None:
    source_contents = (
        sdist_contents if sdist_contents is not None else validate_sdist(sdist).sidecar
    )
    package_contents = (
        wheel_contents if wheel_contents is not None else validate_wheel(wheel).sidecar
    )
    if source_contents.keys() != package_contents.keys():
        _fail(f"{wheel}: packaged sidecar inventory differs from the sdist source")
    mismatched = sorted(
        name for name in source_contents if source_contents[name] != package_contents[name]
    )
    if mismatched:
        _fail(f"{wheel}: packaged sidecar differs from the sdist source: {', '.join(mismatched)}")


def validate_dashboard_source_equivalence(
    sdist: Path,
    wheel: Path,
    *,
    sdist_bundle: bytes | None = None,
    wheel_bundle: bytes | None = None,
) -> None:
    source = sdist_bundle if sdist_bundle is not None else validate_sdist(sdist).dashboard_bundle
    package = wheel_bundle if wheel_bundle is not None else validate_wheel(wheel).dashboard_bundle
    if source != package:
        _fail(f"{wheel}: dashboard source bundle differs from the sdist bundle")


def validate_dashboard_parts_equivalence(
    sdist: Path,
    wheel: Path,
    *,
    sdist_parts: bytes | None = None,
    wheel_parts: bytes | None = None,
) -> None:
    source = sdist_parts if sdist_parts is not None else validate_sdist(sdist).dashboard_parts
    package = wheel_parts if wheel_parts is not None else validate_wheel(wheel).dashboard_parts
    if source != package:
        _fail(f"{wheel}: dashboard parts package differs from the sdist's")


def validate_docs_equivalence(
    sdist: Path,
    wheel: Path,
    *,
    sdist_docs: dict[str, bytes] | None = None,
    wheel_docs: dict[str, bytes] | None = None,
) -> None:
    source = sdist_docs if sdist_docs is not None else validate_sdist(sdist).docs
    package = wheel_docs if wheel_docs is not None else validate_wheel(wheel).docs
    if source.keys() != package.keys():
        _fail(f"{wheel}: packaged documentation inventory differs from the sdist's")
    mismatched = sorted(name for name in source if source[name] != package[name])
    if mismatched:
        _fail(f"{wheel}: packaged documentation differs from the sdist's: {', '.join(mismatched)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args(argv)
    sdists = [path for path in args.archives if path.name.endswith(".tar.gz")]
    wheels = [path for path in args.archives if path.suffix == ".whl"]
    if len(sdists) != 1 or len(wheels) != 1:
        parser.error("pass exactly one .tar.gz source distribution and one .whl wheel")
    sdist_contents = validate_sdist(sdists[0])
    wheel_contents = validate_wheel(wheels[0])
    validate_sidecar_equivalence(
        sdists[0],
        wheels[0],
        sdist_contents=sdist_contents.sidecar,
        wheel_contents=wheel_contents.sidecar,
    )
    validate_dashboard_source_equivalence(
        sdists[0],
        wheels[0],
        sdist_bundle=sdist_contents.dashboard_bundle,
        wheel_bundle=wheel_contents.dashboard_bundle,
    )
    validate_dashboard_parts_equivalence(
        sdists[0],
        wheels[0],
        sdist_parts=sdist_contents.dashboard_parts,
        wheel_parts=wheel_contents.dashboard_parts,
    )
    validate_docs_equivalence(
        sdists[0],
        wheels[0],
        sdist_docs=sdist_contents.docs,
        wheel_docs=wheel_contents.docs,
    )
    print(f"validated {sdists[0]} and {wheels[0]}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
