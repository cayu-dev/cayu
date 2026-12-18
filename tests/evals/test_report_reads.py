"""A report must never replace a file the command read to produce it."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cayu.cli.metrics import run_metrics
from cayu.cli.objectives import run_objectives
from cayu.evals.benchmark_synthetic import write_synthetic_benchmark_package


def test_reports_preserve_observed_reads(tmp_path):
    # Python audit hooks cannot be removed. Keep this one out of the test runner.
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], check=True)


def _projects(base):
    corpus = Path(__file__).parents[2] / "examples/improvement_objectives/evals/improvement.json"
    for state, package in (
        ("directory", '"bench"'),
        ("manifest", '"bench/benchmark.json"'),
        ("custom", '"bench/custom.json"'),
        ("named-directory", '"benchmark.json"'),
        ("root", '"benchmark.json"'),
        ("root-custom", '"custom.json"'),
        ("root-missing", '"benchmark.json"'),
        ("overlap", '"bench"'),
        ("module-outside", '"bench"'),
        ("source-missing", '"bench"'),
        ("missing-input", '"bench"'),
        ("wrong-file-type", '"bench"'),
        ("duplicate-corpus", '"bench"'),
        ("unknown-key", '"bench"'),
        ("outside", '"../bench"'),
        ("missing", '"absent"'),
        ("wrong-type", "false"),
        ("duplicate", '"bench", "bench"'),
        ("same-package", '"bench", "bench/benchmark.json"'),
        ("invalid-input", '"bench"'),
        ("broken-project", '"bench"'),
        ("broken-objectives", '"bench"'),
        ("broken-metrics", '"bench"'),
        ("missing-objectives", '"bench"'),
        ("missing-metrics", '"bench"'),
    ):
        root = base / state
        folder = root / ("benchmark.json" if state == "named-directory" else "bench")
        if state in {"root", "root-custom"}:
            folder = root
        manifest = write_synthetic_benchmark_package(folder)
        if state in {"custom", "root-custom"}:
            manifest.rename(folder / "custom.json")
        if state == "invalid-input":
            (folder / "inputs/pixel.png").write_bytes(b"changed")
        (root / "cases.json").write_bytes(corpus.read_bytes())
        if state == "missing-input":
            (folder / "inputs/pixel.png").unlink()
        if state != "source-missing":
            (root / "checks.py").touch()
        (root / "score.py").touch()
        private = root / "private"
        private.mkdir()
        for name in ("split", "answers", "other"):
            (private / name).touch()
        config = f"""[tool.cayu.improvement]
objectives = "goals.toml"
metrics = "measures.toml"
corpora = ["cases.json"]
benchmark_packages = [{package}]
eval_targets = ["checks:run"]
evaluator_only_paths = ["private"]
[tool.cayu.improvement.host_scorers."checks:run"]
entry_point = "score:grade"
withheld = ["private/answers"]
[tool.cayu.improvement.held_out."checks:run"]
split = "private/split"
"""
        goals = """schema_version=1
sampled_review_rate_bps=0
[[correctness_floor]]
suite_id="refund-regressions"
"""
        if state == "module-outside":
            config = config.replace('["checks:run"]', '["checks:run", "pathlib:run"]')
        if state == "wrong-file-type":
            config = config.replace('["cases.json"]', '["cases.json", "private"]')
        if state == "duplicate-corpus":
            config = config.replace('["cases.json"]', '["cases.json", "cases.json"]')
        if state == "unknown-key":
            config += "unknown=true\n"
        if state == "overlap":
            goals += '[mutable_surfaces]\nbody_paths=["bench"]\n'
        for name, text, kind in (
            ("pyproject.toml", config, "project"),
            ("goals.toml", goals, "objectives"),
            ("measures.toml", "schema_version=1\ncorrectness_target=1\n", "metrics"),
        ):
            if state != f"missing-{kind}":
                (root / name).write_text(text + ("bad=[" if state == f"broken-{kind}" else ""))
        yield root, state in {"directory", "manifest", "custom", "named-directory"}


def _run(command, root, output=None):
    args = Namespace(project=str(root), output_format="json", output=output)
    stream = io.StringIO()
    with redirect_stdout(stream), redirect_stderr(stream):
        status = command(args)
    return status, stream.getvalue()


def _snapshot(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, info.st_mtime_ns


def _check_reads(base):
    active = False
    files = set()
    directories = set()

    def observe(event, args):
        if not active or event not in {"open", "os.scandir", "os.listdir"}:
            return
        if event == "open" and args[2] & os.O_WRONLY:
            return
        if isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.is_relative_to(root):
                (files if event == "open" else directories).add(path)

    sys.addaudithook(observe)
    runs = checks = 0
    for root, valid in _projects(base):
        for command in (run_metrics, run_objectives):
            files.clear()
            directories.clear()
            active = True
            try:
                status, report = _run(command, root)
            finally:
                active = False
            assert status == (0 if valid else 2), (root, report)
            assert root / "pyproject.toml" in files
            if valid or root.name in {"root", "root-custom"}:
                assert any(p.suffix == ".png" for p in files)
                assert root / "private" in directories
            # Include directory contents even if the command only enumerated them.
            for directory in directories:
                if directory.is_dir():
                    files.update(p for p in directory.iterdir() if p.is_file())
            for path in sorted(files):
                before = _snapshot(path)
                status, response = _run(command, root, str(path))
                assert _snapshot(path) == before, (command.__name__, root.name, path)
                assert status == 2 and (
                    "must not overwrite" in response or "without --output" in response
                ), (path, response)
                checks += 1
            if valid:
                dest = root / "report"
                assert _run(command, root, str(dest)) == (0, "")
                assert dest.read_text() == report
                dest.unlink()
            if root.name.startswith("root"):
                dest = base / "separate-report"
                status, message = _run(command, root, str(dest))
                assert status == 2 and not dest.exists()
                assert "benchmark manifest at the project root" in message
                assert "without --output" in message
            runs += 1
    print(f"Checked {checks} observed inputs across {runs} command runs.")


if __name__ == "__main__":
    _check_reads(Path(sys.argv[1]))
