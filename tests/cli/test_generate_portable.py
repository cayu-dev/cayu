from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.cli.test_generate import _bypass_coding_dependency_preflight

from cayu.cli import main


@pytest.mark.parametrize(
    "options",
    [[], ["--without", "knowledge,memory"], ["--preset", "b2b"]],
    ids=["default", "without-knowledge", "b2b"],
)
def test_generate_portable(tmp_path, monkeypatch, capsys, options):
    name = "example-agent"
    assert main(["new", name, "--dir", str(tmp_path), "--provider", "openai", *options]) == 0
    project = tmp_path / name
    monkeypatch.chdir(project)
    assert (
        main(["generate", "tool", "deliver_result", "--agent", name, "--effect", "external"]) == 0
    )
    production = Path("agents/registration.py").read_bytes()
    command = ["generate", "portable", "--agent", name, "--answer-tool", "deliver_result"]
    binding = Path("evals/portable.py")
    assert main(["generate", "portable", "--agent", "missing", "--answer-tool", "finish"]) == 2
    assert main([*command, "--dry-run"]) == 0
    assert not binding.exists()
    assert main(command) == 0
    assert main(command) == 0
    assert Path("agents/registration.py").read_bytes() == production
    capsys.readouterr()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy; runpy.run_path('tests/test_portable_adapter.py')['test_portable_answer']()",
        ],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    binding.write_text("# custom\n")
    assert main(command) == 1
    assert binding.read_text() == "# custom\n"


def test_coding_slice_needs_custom_registration(tmp_path, monkeypatch, capsys):
    _bypass_coding_dependency_preflight(monkeypatch)
    assert main(["new", "example", "--preset", "coding", "--dir", str(tmp_path)]) == 0
    monkeypatch.chdir(tmp_path / "example")
    assert main(["generate", "slice", "publish", "--tool", "finish", "--effect", "external"]) == 0
    capsys.readouterr()
    assert main(["generate", "portable", "--agent", "publish", "--answer-tool", "finish"]) == 2
    assert "custom binding" in capsys.readouterr().out
    assert not Path("evals/portable.py").exists()
