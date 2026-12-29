from __future__ import annotations

import json
from base64 import urlsafe_b64encode
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import pytest

import cayu.build_provenance as build_provenance_module
from cayu.build_provenance import (
    RUNTIME_BUILD_PROVENANCE_ENV,
    RUNTIME_BUILD_PROVENANCE_STRICT_ENV,
    RuntimeBuildArtifactKind,
    RuntimeBuildProvenance,
    RuntimeBuildProvenanceAvailability,
    RuntimeBuildProvenanceOrigin,
    RuntimeBuildProvenanceStrength,
    _development_source_tree_provenance,
    _wheel_record_provenance,
    current_runtime_build_provenance,
    legacy_runtime_build_provenance,
)
from cayu.runtime.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentityAvailability,
    build_execution_profile_identity,
    changed_execution_profile_components,
)
from cayu.sessions.records import runtime_build_provenance_from_session_metadata
from cayu.snapshots.base import execution_profile_snapshot_ref


def _artifact_provenance(
    marker: str,
    *,
    source_revision: str | None = None,
    origin: RuntimeBuildProvenanceOrigin = RuntimeBuildProvenanceOrigin.EXPLICIT_MANIFEST,
    artifact_kind: RuntimeBuildArtifactKind = RuntimeBuildArtifactKind.OTHER,
) -> RuntimeBuildProvenance:
    return RuntimeBuildProvenance.from_artifact_digest(
        origin=origin,
        artifact_kind=artifact_kind,
        artifact_digest=sha256(marker.encode()).hexdigest(),
        source_revision=source_revision,
    )


def _profile(provenance: RuntimeBuildProvenance):
    return build_execution_profile_identity(
        runtime_name="cayu",
        runtime_version="0.4.0",
        provider_name="fake",
        model="fake-model",
        durable_system_prompt=None,
        direct_tools=(),
        tool_catalogue_revision=f"sha256:{'c' * 64}",
        runtime_build_provenance=provenance,
    )


def test_same_runtime_version_with_different_builds_changes_runtime_profile() -> None:
    build_a = _profile(_artifact_provenance("build-a"))
    build_b = _profile(_artifact_provenance("build-b"))

    assert build_a.fingerprint != build_b.fingerprint
    assert changed_execution_profile_components(build_a, build_b) == (
        ExecutionProfileComponentClass.RUNTIME,
    )


def test_source_revision_is_diagnostic_not_runtime_identity() -> None:
    first = _artifact_provenance("same-artifact", source_revision="revision-a")
    second = _artifact_provenance("same-artifact", source_revision="revision-b")

    assert first.fingerprint == second.fingerprint
    assert _profile(first) == _profile(second)


def test_snapshot_profile_retains_reconstructible_build_provenance() -> None:
    provenance = _artifact_provenance("portable-build", source_revision="revision-a")
    profile = _profile(provenance)
    snapshot_profile = execution_profile_snapshot_ref(profile)

    assert profile.runtime_build_provenance == provenance.model_copy(
        update={"source_revision": None}
    )
    assert snapshot_profile.runtime_build_provenance == profile.runtime_build_provenance


def test_missing_build_provenance_is_unavailable_not_a_wildcard() -> None:
    legacy = runtime_build_provenance_from_session_metadata({})
    profile = _profile(legacy)
    runtime_component = profile.component(ExecutionProfileComponentClass.RUNTIME)

    assert legacy.origin is RuntimeBuildProvenanceOrigin.LEGACY_RECORD
    assert legacy.availability is RuntimeBuildProvenanceAvailability.UNAVAILABLE
    assert runtime_component.availability is ExecutionProfileIdentityAvailability.UNAVAILABLE
    assert legacy == legacy_runtime_build_provenance()


def test_wheel_record_projection_covers_code_and_distribution_metadata() -> None:
    class Distribution:
        def __init__(self, metadata_hash: str) -> None:
            self._record = "\n".join(
                (
                    "cayu/applications.py,sha256=code-hash,123",
                    "cayu/__pycache__/applications.cpython-314.pyc,,234",
                    f"cayu-0.4.0.dist-info/METADATA,sha256={metadata_hash},45",
                    "cayu-0.4.0.dist-info/RECORD,,67",
                )
            )

        def read_text(self, filename: str) -> str | None:
            return self._record if filename == "RECORD" else None

    first = _wheel_record_provenance(
        Distribution("metadata-a")  # ty: ignore[invalid-argument-type]
    )
    changed = _wheel_record_provenance(
        Distribution("metadata-b")  # ty: ignore[invalid-argument-type]
    )

    assert first is not None
    assert changed is not None
    assert first.origin is RuntimeBuildProvenanceOrigin.WHEEL_RECORD
    assert first.strength is RuntimeBuildProvenanceStrength.STRUCTURAL
    assert first.fingerprint != changed.fingerprint


def test_wheel_record_projection_covers_hashed_runtime_bytecode() -> None:
    class Distribution:
        def __init__(self, bytecode_hash: str) -> None:
            self._record = "\n".join(
                (
                    f"cayu/__pycache__/applications.cpython-314.pyc,sha256={bytecode_hash},234",
                    "cayu-0.4.0.dist-info/METADATA,sha256=metadata,45",
                    "cayu-0.4.0.dist-info/RECORD,,67",
                )
            )

        def read_text(self, filename: str) -> str | None:
            return self._record if filename == "RECORD" else None

    first = _wheel_record_provenance(
        Distribution("bytecode-a")  # ty: ignore[invalid-argument-type]
    )
    changed = _wheel_record_provenance(
        Distribution("bytecode-b")  # ty: ignore[invalid-argument-type]
    )

    assert first is not None
    assert changed is not None
    assert first.fingerprint != changed.fingerprint


def test_wheel_record_projection_rejects_uncovered_unhashed_bytecode() -> None:
    class Distribution:
        def read_text(self, filename: str) -> str | None:
            if filename == "RECORD":
                return "cayu/__pycache__/applications.cpython-314.pyc,,234\n"
            return None

    assert (
        _wheel_record_provenance(
            Distribution()  # ty: ignore[invalid-argument-type]
        )
        is None
    )


@pytest.mark.parametrize("uncovered_hash", [None, "unsupported"])
def test_wheel_record_projection_rejects_uncovered_behavior_files(
    monkeypatch,
    uncovered_hash: str | None,
) -> None:
    class Distribution:
        def __init__(self) -> None:
            behavior_hash = "" if uncovered_hash is None else "sha512=not-authoritative"
            self._record = "\n".join(
                (
                    "cayu/__init__.py,sha256=covered,10",
                    f"cayu/applications.py,{behavior_hash},20",
                    "cayu-0.4.0.dist-info/RECORD,,30",
                )
            )

        def read_text(self, filename: str) -> str | None:
            return self._record if filename == "RECORD" else None

    distribution = Distribution()
    assert (
        _wheel_record_provenance(
            distribution  # ty: ignore[invalid-argument-type]
        )
        is None
    )

    monkeypatch.setattr(
        build_provenance_module.metadata, "distribution", lambda _name: distribution
    )
    monkeypatch.setattr(build_provenance_module, "_distribution_is_editable", lambda _value: False)
    monkeypatch.setattr(
        build_provenance_module,
        "_distribution_owns_runtime_module",
        lambda _distribution, _runtime_module, _record_entries=None: True,
    )
    monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, "1")
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="only available/application_versioned evidence"):
            current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()


def test_source_checkout_ignores_an_unrelated_same_name_wheel_distribution(
    tmp_path,
    monkeypatch,
) -> None:
    unrelated_site = tmp_path / "unrelated-site"
    unrelated_package = unrelated_site / "cayu"
    unrelated_distribution = unrelated_site / "cayu-9.9.9.dist-info"
    unrelated_package.mkdir(parents=True)
    unrelated_distribution.mkdir()
    fake_module = unrelated_package / "build_provenance.py"
    fake_module.write_text("UNRELATED = True\n", encoding="utf-8")
    metadata_file = unrelated_distribution / "METADATA"
    metadata_file.write_text(
        "Metadata-Version: 2.1\nName: cayu\nVersion: 9.9.9\n",
        encoding="utf-8",
    )

    def record_entry(path, content: bytes) -> str:
        digest = urlsafe_b64encode(sha256(content).digest()).rstrip(b"=").decode("ascii")
        return f"{path},sha256={digest},{len(content)}"

    (unrelated_distribution / "RECORD").write_text(
        "\n".join(
            (
                record_entry("cayu/build_provenance.py", fake_module.read_bytes()),
                record_entry("cayu-9.9.9.dist-info/METADATA", metadata_file.read_bytes()),
                "cayu-9.9.9.dist-info/RECORD,,",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(unrelated_site))
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed.origin is RuntimeBuildProvenanceOrigin.DEVELOPMENT_SOURCE_TREE
    assert observed.artifact_kind is RuntimeBuildArtifactKind.SOURCE_TREE


def test_development_tree_identity_is_deterministic_and_explicitly_weak(tmp_path) -> None:
    package_root = tmp_path / "cayu"
    package_root.mkdir()
    (package_root / "runtime.py").write_text("BUILD = 'a'\n", encoding="utf-8")

    first = _development_source_tree_provenance(package_root)
    repeated = _development_source_tree_provenance(package_root)
    (package_root / "runtime.py").write_text("BUILD = 'b'\n", encoding="utf-8")
    changed = _development_source_tree_provenance(package_root)

    assert first == repeated
    assert first.origin is RuntimeBuildProvenanceOrigin.DEVELOPMENT_SOURCE_TREE
    assert first.strength is RuntimeBuildProvenanceStrength.APPLICATION_VERSIONED
    assert first.fingerprint != changed.fingerprint


def test_explicit_oci_manifest_is_loaded_once_and_preserves_digest_domain(
    monkeypatch,
) -> None:
    provenance = _artifact_provenance(
        "sha256:deployed-image",
        source_revision="0123456789abcdef",
        origin=RuntimeBuildProvenanceOrigin.OCI_IMAGE_DIGEST,
        artifact_kind=RuntimeBuildArtifactKind.OCI_IMAGE,
    )
    monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, provenance.model_dump_json())
    monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, "1")
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
        monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, json.dumps({"invalid": True}))
        repeated = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed == provenance
    assert repeated == provenance
    assert observed.artifact_kind is RuntimeBuildArtifactKind.OCI_IMAGE


def test_strict_startup_rejects_weak_build_provenance(monkeypatch) -> None:
    weak = RuntimeBuildProvenance.from_artifact_digest(
        origin=RuntimeBuildProvenanceOrigin.EXPLICIT_MANIFEST,
        artifact_kind=RuntimeBuildArtifactKind.OTHER,
        artifact_digest=sha256(b"weak-explicit-build").hexdigest(),
        strength=RuntimeBuildProvenanceStrength.APPLICATION_VERSIONED,
    )
    monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, weak.model_dump_json())
    monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, "1")
    current_runtime_build_provenance.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="only available/application_versioned evidence"):
            current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()


def test_wheel_provenance_reads_record_once_without_touching_files_or_scanning_paths(
    monkeypatch,
) -> None:
    runtime_module_path = Path(build_provenance_module.__file__).resolve(strict=True)
    record_lines = [
        f"cayu/module_{index:03d}.py,sha256=hash-{index:03d},{100 + index}" for index in range(300)
    ]
    record_lines.extend(
        (
            "cayu/build_provenance.py,sha256=runtime-module-hash,512",
            "cayu/__pycache__/build_provenance.cpython-314.pyc,,256",
            "cayu-0.4.0.dist-info/METADATA,sha256=metadata-hash,48",
            "cayu-0.4.0.dist-info/RECORD,,",
        )
    )
    record_text = "\n".join(record_lines) + "\n"

    class CountingDistribution:
        def __init__(self) -> None:
            self.record_reads = 0
            self.located_paths: list[str] = []

        @property
        def files(self):
            raise AssertionError("distribution.files must not be accessed")

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return None
            if filename == "RECORD":
                self.record_reads += 1
                return record_text
            return None

        def locate_file(self, path: str) -> Path:
            self.located_paths.append(str(path))
            if str(path) == "cayu/build_provenance.py":
                return runtime_module_path
            raise AssertionError(f"unexpected locate_file call for {path}")

    distribution = CountingDistribution()
    monkeypatch.setattr(
        build_provenance_module.metadata, "distribution", lambda _name: distribution
    )
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed.origin is RuntimeBuildProvenanceOrigin.WHEEL_RECORD
    assert observed.strength is RuntimeBuildProvenanceStrength.STRUCTURAL
    assert distribution.record_reads == 1
    assert distribution.located_paths == ["cayu/build_provenance.py"]


def test_wheel_record_digest_matches_pinned_value_and_ignores_missing_files_on_disk(
    tmp_path,
) -> None:
    site = tmp_path / "site-packages"
    package_dir = site / "cayu"
    pycache_dir = package_dir / "__pycache__"
    dist_info = site / "cayu-0.4.0.dist-info"
    pycache_dir.mkdir(parents=True)
    dist_info.mkdir(parents=True)

    module_file = package_dir / "build_provenance.py"
    init_file = package_dir / "__init__.py"
    pyc_file = pycache_dir / "build_provenance.cpython-314.pyc"
    metadata_file = dist_info / "METADATA"

    module_file.write_bytes(b"BUILD_PROVENANCE = 1\n")
    init_file.write_bytes(b'__version__ = "0.4.0"\n')
    pyc_file.write_bytes(b"pyc-bytes")
    metadata_file.write_bytes(b"Metadata-Version: 2.1\nName: cayu\nVersion: 0.4.0\n")

    def record_entry(path: str, content: bytes) -> str:
        digest = urlsafe_b64encode(sha256(content).digest()).rstrip(b"=").decode("ascii")
        return f"{path},sha256={digest},{len(content)}"

    (dist_info / "RECORD").write_text(
        "\n".join(
            (
                record_entry("cayu/build_provenance.py", module_file.read_bytes()),
                record_entry("cayu/__init__.py", init_file.read_bytes()),
                "cayu/__pycache__/build_provenance.cpython-314.pyc,,9",
                record_entry("cayu-0.4.0.dist-info/METADATA", metadata_file.read_bytes()),
                "cayu-0.4.0.dist-info/RECORD,,",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    distribution = metadata.PathDistribution(dist_info)
    complete = _wheel_record_provenance(distribution)
    assert complete is not None
    assert (
        complete.artifact_digest
        == "4c40f53847a07458be034e5ae4c7a0dadb7fe5b5bf3948bd9b523c3ec05e02ca"
    )
    assert (
        complete.fingerprint == "5e4317151ee3e3d0975be9fa85147a5a032a15ded0c590b17386540f3e2c17d4"
    )

    init_file.unlink()
    pyc_file.unlink()
    with_missing = _wheel_record_provenance(distribution)
    assert with_missing == complete


@pytest.mark.parametrize("missing_mode", ["none", "file_not_found"])
def test_distribution_without_record_falls_back_to_source_tree_identity(
    monkeypatch,
    missing_mode: str,
) -> None:
    class DistributionWithoutRecord:
        @property
        def files(self):
            raise AssertionError("distribution.files must not be accessed")

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return None
            if filename == "RECORD":
                if missing_mode == "file_not_found":
                    raise FileNotFoundError("RECORD")
                return None
            return None

        def locate_file(self, path: str) -> Path:
            raise AssertionError(f"unexpected locate_file call for {path}")

    monkeypatch.setattr(
        build_provenance_module.metadata,
        "distribution",
        lambda _name: DistributionWithoutRecord(),
    )
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed.origin is RuntimeBuildProvenanceOrigin.DEVELOPMENT_SOURCE_TREE
    assert observed.artifact_kind is RuntimeBuildArtifactKind.SOURCE_TREE


def test_unrelated_same_name_distribution_does_one_lookup_and_is_ignored(
    tmp_path,
    monkeypatch,
) -> None:
    unrelated_module = tmp_path / "other" / "cayu" / "build_provenance.py"
    unrelated_module.parent.mkdir(parents=True)
    unrelated_module.write_text("UNRELATED = True\n", encoding="utf-8")

    record_lines = [
        f"cayu/module_{index:03d}.py,sha256=hash-{index:03d},{100 + index}" for index in range(250)
    ]
    record_lines.extend(
        (
            "cayu/build_provenance.py,sha256=unrelated-hash,17",
            "cayu-9.9.9.dist-info/RECORD,,",
        )
    )
    record_text = "\n".join(record_lines) + "\n"

    class UnrelatedDistribution:
        def __init__(self) -> None:
            self.record_reads = 0
            self.located_paths: list[str] = []

        @property
        def files(self):
            raise AssertionError("distribution.files must not be accessed")

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return None
            if filename == "RECORD":
                self.record_reads += 1
                return record_text
            return None

        def locate_file(self, path: str) -> Path:
            self.located_paths.append(str(path))
            return unrelated_module

    distribution = UnrelatedDistribution()
    monkeypatch.setattr(
        build_provenance_module.metadata, "distribution", lambda _name: distribution
    )
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed.origin is RuntimeBuildProvenanceOrigin.DEVELOPMENT_SOURCE_TREE
    assert observed.artifact_kind is RuntimeBuildArtifactKind.SOURCE_TREE
    assert distribution.record_reads == 1
    assert distribution.located_paths == ["cayu/build_provenance.py"]


def test_wheel_provenance_accepts_absolute_record_paths_with_single_lookup(
    monkeypatch,
) -> None:
    runtime_module_path = Path(build_provenance_module.__file__).resolve(strict=True)
    absolute_runtime_entry = runtime_module_path.as_posix()
    site_prefix = runtime_module_path.parents[1].as_posix()
    record_lines = [
        f"{site_prefix}/cayu/module_{index:03d}.py,sha256=hash-{index:03d},{100 + index}"
        for index in range(250)
    ]
    record_lines.extend(
        (
            f"{absolute_runtime_entry},sha256=runtime-module-hash,512",
            f"{site_prefix}/cayu-0.4.0.dist-info/METADATA,sha256=metadata-hash,48",
            f"{site_prefix}/cayu-0.4.0.dist-info/RECORD,,",
        )
    )
    record_text = "\n".join(record_lines) + "\n"

    class AbsolutePathDistribution:
        def __init__(self) -> None:
            self.record_reads = 0
            self.located_paths: list[str] = []

        @property
        def files(self):
            raise AssertionError("distribution.files must not be accessed")

        def read_text(self, filename: str) -> str | None:
            if filename == "direct_url.json":
                return None
            if filename == "RECORD":
                self.record_reads += 1
                return record_text
            return None

        def locate_file(self, path: str) -> Path:
            self.located_paths.append(str(path))
            return Path(path)

    distribution = AbsolutePathDistribution()
    monkeypatch.setattr(
        build_provenance_module.metadata, "distribution", lambda _name: distribution
    )
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_BUILD_PROVENANCE_STRICT_ENV, raising=False)
    current_runtime_build_provenance.cache_clear()
    try:
        observed = current_runtime_build_provenance()
    finally:
        current_runtime_build_provenance.cache_clear()

    assert observed.origin is RuntimeBuildProvenanceOrigin.WHEEL_RECORD
    assert observed.strength is RuntimeBuildProvenanceStrength.STRUCTURAL
    assert distribution.record_reads == 1
    assert distribution.located_paths == [absolute_runtime_entry]
