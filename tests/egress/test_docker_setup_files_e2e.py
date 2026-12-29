"""End-to-end Docker test for staging hash-locked wheels via setup_files.

Proves that a virtual-egress sandbox whose policy denies package-index access
can stage a hash-locked ``requirements.txt`` and wheel before setup commands
run, install the wheel offline with ``pip install --no-index --require-hashes``,
and import the installed package while keeping the egress boundary intact.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import pytest

from cayu.egress import (
    ApprovedEgressDestination,
    HttpEgressPolicy,
    VirtualEgressEnvironmentFactory,
)
from cayu.environments import EnvironmentFactoryReleaseAction, EnvironmentFactoryRequest
from cayu.runners import DockerWorkloadRestrictions
from cayu.runners.base import ExecCommand

pytest.importorskip("cryptography")

from cayu.egress.docker_adapter import DEFAULT_SIDECAR_IMAGE, DockerEgressAdapter

CONTAINER_IMAGE = "python:3.12-slim"


def _docker_available() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        result = subprocess.run(["docker", "info"], capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


_DOCKER_AVAILABLE = _docker_available()
if os.environ.get("CAYU_REQUIRE_DOCKER_EGRESS") == "1" and not _DOCKER_AVAILABLE:
    raise RuntimeError("CAYU_REQUIRE_DOCKER_EGRESS=1 but the Docker daemon is unavailable.")

pytestmark = [
    pytest.mark.process,
    pytest.mark.skipif(
        not _DOCKER_AVAILABLE,
        reason="Docker daemon not available for virtual-egress setup_files E2E.",
    ),
]


@pytest.fixture(scope="module", autouse=True)
def _images_pulled() -> None:
    for image in (DEFAULT_SIDECAR_IMAGE, CONTAINER_IMAGE):
        present = subprocess.run(
            ["docker", "image", "inspect", image], capture_output=True, timeout=30
        )
        if present.returncode == 0:
            continue
        for attempt in range(1, 5):
            pulled = subprocess.run(
                ["docker", "pull", "--quiet", image],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if pulled.returncode == 0:
                break
            if attempt == 4:
                pytest.fail(f"docker pull {image} failed: {pulled.stderr[-2000:]}")
            time.sleep(5 * attempt)


def _build_demo_wheel() -> tuple[str, bytes, str]:
    """Build a minimal pure-Python wheel in memory and return (filename, bytes, sha256)."""

    filename = "offline_demo_pkg-0.1.0-py3-none-any.whl"
    dist_info = "offline_demo_pkg-0.1.0.dist-info"
    files = {
        "offline_demo_pkg/__init__.py": (
            b'def greet(name: str) -> str:\n    return f"hello from offline wheel, {name}"\n'
        ),
        f"{dist_info}/METADATA": (
            b"Metadata-Version: 2.1\nName: offline-demo-pkg\nVersion: 0.1.0\n"
        ),
        f"{dist_info}/WHEEL": (
            b"Wheel-Version: 1.0\n"
            b"Generator: test-wheel-builder\n"
            b"Root-Is-Purelib: true\n"
            b"Tag: py3-none-any\n"
        ),
    }

    record_lines: list[str] = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arcname, content in files.items():
            archive.writestr(arcname, content)
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(content).digest())
                .rstrip(b"=")
                .decode("ascii")
            )
            record_lines.append(f"{arcname},sha256={digest},{len(content)}")
        record_name = f"{dist_info}/RECORD"
        record_lines.append(f"{record_name},,")
        archive.writestr(record_name, ("\n".join(record_lines) + "\n").encode("utf-8"))

    wheel_bytes = buf.getvalue()
    return filename, wheel_bytes, hashlib.sha256(wheel_bytes).hexdigest()


def test_docker_virtual_egress_installs_hash_locked_staged_wheel_without_package_index(
    tmp_path: Path,
) -> None:
    wheel_name, wheel_bytes, wheel_sha256 = _build_demo_wheel()
    requirements_path = tmp_path / "requirements.txt"
    requirements_path.write_text(
        f"offline-demo-pkg==0.1.0 --hash=sha256:{wheel_sha256}\n",
        encoding="utf-8",
    )

    # Policy allows only an unrelated API host; package indexes (pypi.org,
    # files.pythonhosted.org) are NOT permitted.
    factory = VirtualEgressEnvironmentFactory(
        policies={
            "api-only": HttpEgressPolicy(
                name="api-only",
                allowed_hosts=["api.example.invalid"],
                allowed_endpoints=[("GET", "/v1/health")],
            )
        },
        approved_destinations=[
            ApprovedEgressDestination(
                destination="api.example.invalid",
                policy_name="api-only",
            )
        ],
        adapter=DockerEgressAdapter(workload_restrictions=DockerWorkloadRestrictions()),
        image=CONTAINER_IMAGE,
        setup_files={
            "requirements.txt": requirements_path,
            f"wheels/{wheel_name}": wheel_bytes,
        },
        setup_commands=[
            "python -m venv /workspace/.venv && "
            "/workspace/.venv/bin/pip install --quiet --no-cache-dir "
            "--no-index --require-hashes --find-links wheels -r requirements.txt",
        ],
    )

    async def scenario() -> None:
        result = await factory.create(
            EnvironmentFactoryRequest(
                session_id="docker-setup-files-e2e",
                agent_name="offline-installer",
                environment_name="sandbox",
            )
        )
        try:
            runner = result.environment.runner
            assert runner is not None

            # 1. Imported package works from the venv installed during setup_commands.
            imported = await runner.exec(
                ExecCommand.process(
                    "/workspace/.venv/bin/python",
                    "-c",
                    "import offline_demo_pkg; print(offline_demo_pkg.greet('sandbox'))",
                ),
                timeout_s=30,
            )
            assert imported.exit_code == 0, imported.stderr
            assert imported.stdout.strip() == "hello from offline wheel, sandbox"

            # 2. Staged files stay in the sandbox afterwards, owned by the sandbox user.
            staged = await runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    (
                        "import os, pathlib; "
                        "p = pathlib.Path('/workspace/requirements.txt'); "
                        "w = pathlib.Path('/workspace/wheels/" + wheel_name + "'); "
                        "assert p.is_file() and w.is_file(); "
                        "assert os.stat(p).st_uid == os.getuid(); "
                        "assert os.stat(w).st_uid == os.getuid(); "
                        "print('staged-ok')"
                    ),
                ),
                timeout_s=30,
            )
            assert staged.exit_code == 0, staged.stderr
            assert staged.stdout.strip() == "staged-ok"

            # 3. Egress policy still denies reaching the package index.
            denied = await runner.exec(
                ExecCommand.process(
                    "python3",
                    "-c",
                    (
                        "import urllib.request, urllib.error\n"
                        "try:\n"
                        "    urllib.request.urlopen('https://pypi.org/simple/', timeout=5)\n"
                        "    raise SystemExit(1)\n"
                        "except Exception:\n"
                        "    print('pypi-denied')\n"
                    ),
                ),
                timeout_s=30,
            )
            assert denied.exit_code == 0, denied.stderr
            assert denied.stdout.strip() == "pypi-denied"
        finally:
            assert result.release is not None
            await result.release(EnvironmentFactoryReleaseAction.DISCARD)

    asyncio.run(scenario())
