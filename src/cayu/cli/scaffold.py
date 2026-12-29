"""``cayu new`` — scaffold a safe, verifiable Cayu agent project."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import sys
import tempfile
import tomllib
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cayu._operator_credentials import (
    ENVIRONMENT_OPERATOR_AUTH_TARGET,
    OPERATOR_PASSWORD_VARIABLE,
    OPERATOR_USERNAME_VARIABLE,
)
from cayu._version import package_version
from cayu.cli._bounded_command import (
    BoundedCommandOutputOverflowError,
    BoundedCommandReadError,
    BoundedCommandStartError,
    BoundedCommandTimeoutError,
    run_bounded_command,
)
from cayu.cli._guarded_tree_publication import (
    DestinationPolicy,
    GuardedTreePublicationError,
    GuardedTreeStage,
    _tag_filesystem_operation,
    filesystem_operation_name,
    publish_guarded_tree,
)
from cayu.cli._identity import identity_markdown
from cayu.cli._ruff_layout import wrap_long_constants
from cayu.cli.scaffold_plan import (
    ADAPTERS,
    CAPABILITIES,
    CI_CHOICES,
    ORGANIZATIONS,
    PRESETS,
    WEB_APP,
    ApplicationPlan,
    ScaffoldPlanError,
    capability_dependencies,
    capability_dependents,
    capability_spec,
    normalize_application_plan,
    preset_spec,
    removed_capability_files,
)
from cayu.workspaces.local import LocalWorkspace

_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_SCAFFOLD_COMMAND_TIMEOUT_S = 10.0
_SCAFFOLD_COMMAND_OUTPUT_LIMIT_BYTES = 64 * 1024
_SAFE_SCAFFOLD_ENV_KEYS = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TZ",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
)


class _ScaffoldCommandError(RuntimeError):
    """Bounded, content-safe command failure used by coding scaffolding."""


class _ScaffoldTargetNotEmpty(_ScaffoldCommandError):
    """The guarded publisher positively observed a non-empty target."""


class _ScaffoldCodingPreflightError(_ScaffoldCommandError):
    """Coding dependencies failed before stage population began."""


_SCAFFOLD_OTHER_FILESYSTEM_HINT = (
    "Generate the project in a directory on another filesystem, such as /tmp, and move it here."
)


def _scaffold_publication_directory(target: Path) -> Path:
    parent = target.parent
    if parent.is_absolute():
        return parent
    try:
        return parent.resolve()
    except OSError:
        return parent


def _first_os_error_cause(error: BaseException) -> OSError | None:
    seen: set[int] = set()
    current: BaseException | None = error.__cause__
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError):
            return current
        current = current.__cause__
    return None


def _scaffold_publication_os_error_message(error: OSError, *, target: Path) -> str:
    operation = filesystem_operation_name(error) or "filesystem publication"
    directory = _scaffold_publication_directory(target)
    return (
        f"could not publish scaffold in {directory}: "
        f"{operation} failed ({_scaffold_error_message(error)}). "
        f"{_SCAFFOLD_OTHER_FILESYSTEM_HINT}"
    )


def _translated_scaffold_publication_error(
    error: GuardedTreePublicationError,
    *,
    target: Path | None = None,
) -> _ScaffoldCommandError:
    """Retain bounded shared-owner diagnostics at the scaffold boundary."""

    message = str(error)
    if error.paths:
        message += "; affected paths: " + ", ".join(repr(path) for path in error.paths)
    if target is not None and error.code in {
        "stable_identity_unavailable",
        "no_replace_unavailable",
        "parent_inspection_failed",
    }:
        cause = _first_os_error_cause(error)
        directory = _scaffold_publication_directory(target)
        operation = (filesystem_operation_name(cause) if cause is not None else None) or error.code
        reason = message if cause is None else f"{message}; system error: {cause}"
        message = (
            f"in {directory}: {operation} failed ({reason}). {_SCAFFOLD_OTHER_FILESYSTEM_HINT}"
        )
    translated = _ScaffoldCommandError(message)
    for note in getattr(error, "__notes__", ()):
        translated.add_note(note)
    return translated


def _scaffold_error_message(error: BaseException) -> str:
    """Render bounded exception notes through the CLI's existing error schema."""

    message = str(error)
    for note in getattr(error, "__notes__", ()):
        message += f"; note: {note}"
    return message


def _sanitized_scaffold_git_environment(*, cwd: Path) -> dict[str, str]:
    """Return Git authority confined to ``cwd`` and repository-local config."""

    environment = {key: os.environ[key] for key in _SAFE_SCAFFOLD_ENV_KEYS if key in os.environ}
    environment.update(
        {
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_CEILING_DIRECTORIES": str(cwd.parent.resolve()),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_DISCOVERY_ACROSS_FILESYSTEM": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        }
    )
    return environment


def _run_scaffold_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    allowed_exit_codes: frozenset[int] = frozenset({0}),
) -> str:
    """Run a bounded scaffold command and return bounded combined output."""

    try:
        completed = run_bounded_command(
            argv,
            cwd=cwd,
            env=env,
            timeout_s=_SCAFFOLD_COMMAND_TIMEOUT_S,
            output_limit_bytes=_SCAFFOLD_COMMAND_OUTPUT_LIMIT_BYTES,
        )
    except BoundedCommandStartError:
        raise _ScaffoldCommandError(f"{Path(argv[0]).name} could not start") from None
    except BoundedCommandTimeoutError:
        raise _ScaffoldCommandError(f"{Path(argv[0]).name} timed out") from None
    except BoundedCommandOutputOverflowError:  # pragma: no cover - capture truncates here
        raise _ScaffoldCommandError(f"{Path(argv[0]).name} produced excessive output") from None
    except BoundedCommandReadError:
        raise _ScaffoldCommandError(f"{Path(argv[0]).name} output could not be read") from None
    rendered = completed.output.decode("utf-8", errors="replace")
    if completed.output_truncated:
        rendered += "\n[command output truncated]"
    if completed.returncode not in allowed_exit_codes:
        raise _ScaffoldCommandError(
            f"{Path(argv[0]).name} failed with exit code {completed.returncode}"
        )
    return rendered


def _safe_git_argv(git: str, *arguments: str, hooks_dir: Path) -> list[str]:
    return [
        git,
        "--no-pager",
        "-c",
        "core.fsmonitor=false",
        # A detached post-commit repack can mutate .git while publication seals it.
        "-c",
        "maintenance.auto=false",
        "-c",
        f"core.excludesFile={os.devnull}",
        "-c",
        f"core.attributesFile={os.devnull}",
        "-c",
        f"core.hooksPath={hooks_dir}",
        "-c",
        "commit.gpgSign=false",
        "-c",
        "tag.gpgSign=false",
        *arguments,
    ]


def _scaffold_directory_identity(path: Path) -> tuple[int, int]:
    try:
        identity = path.stat(follow_symlinks=False)
    except OSError:
        raise _ScaffoldCommandError("scaffold target is no longer available") from None
    if not stat.S_ISDIR(identity.st_mode):
        raise _ScaffoldCommandError("scaffold target identity changed")
    return identity.st_dev, identity.st_ino


def _require_safe_scaffold_parent(parent: Path) -> None:
    """Reject shared parents where another OS user can replace temp trees."""

    try:
        parent_stat = parent.stat(follow_symlinks=False)
    except OSError:
        raise _ScaffoldCommandError("scaffold parent is unavailable") from None
    if not stat.S_ISDIR(parent_stat.st_mode):
        raise _ScaffoldCommandError("scaffold parent is not a directory")
    mode = parent_stat.st_mode
    # Reading the user database is only worth it when group write alone decides.
    group_write_decides = (
        os.name != "nt" and bool(mode & stat.S_IWGRP) and not mode & (stat.S_ISVTX | stat.S_IWOTH)
    )
    if _unsafe_shared_scaffold_parent_mode(
        mode,
        platform=os.name,
        group_is_private=group_write_decides and _owned_private_group(parent_stat),
    ):
        raise _ScaffoldCommandError(
            "scaffold parent must not be group/world-writable unless it is sticky "
            "or group-writable only by your own private group"
        )


def _unsafe_shared_scaffold_parent_mode(
    mode: int,
    *,
    platform: str,
    group_is_private: bool = False,
) -> bool:
    """Interpret shared-write and sticky bits only where POSIX modes are authoritative.

    Group write is safe when the group is the owner's private group (the default
    under umask 002 on Ubuntu and Fedora): no other user is in it.
    """

    if platform == "nt" or mode & stat.S_ISVTX:
        return False
    if mode & stat.S_IWOTH:
        return True
    return bool(mode & stat.S_IWGRP) and not group_is_private


def _owned_private_group(parent_stat: os.stat_result) -> bool:
    """Whether the current user owns the directory and its group is theirs alone.

    Membership comes from the local user and group databases: no supplementary
    member other than the user, and no other account with it as its primary
    group (``gr_mem`` lists supplementary members only). Directory services that
    do not enumerate their users cannot prove the second part, so a group they
    share may still look private here.
    """

    if os.name == "nt":
        return False
    import grp
    import pwd

    uid = os.geteuid()
    try:
        user = pwd.getpwuid(uid)
        group = grp.getgrgid(parent_stat.st_gid)
    except KeyError:
        return False
    if not (
        parent_stat.st_uid == uid
        and parent_stat.st_gid == user.pw_gid
        and group.gr_name == user.pw_name
        and set(group.gr_mem) <= {user.pw_name}
    ):
        return False
    return not any(
        entry.pw_gid == parent_stat.st_gid and entry.pw_uid != uid for entry in pwd.getpwall()
    )


def _run_scaffold_git_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    expected_directory_identity: tuple[int, int],
    assert_directory_unchanged: Callable[[], object] | None = None,
) -> str:
    if assert_directory_unchanged is not None:
        assert_directory_unchanged()
    if _scaffold_directory_identity(cwd) != expected_directory_identity:
        raise _ScaffoldCommandError("scaffold target identity changed")
    output = _run_scaffold_command(argv, cwd=cwd, env=env)
    if assert_directory_unchanged is not None:
        assert_directory_unchanged()
    if _scaffold_directory_identity(cwd) != expected_directory_identity:
        raise _ScaffoldCommandError("scaffold target identity changed")
    return output


def _require_scaffold_probe_evidence(
    output: str,
    *,
    command: str,
    required_fragments: tuple[str, ...],
) -> None:
    """Require positive, content-bound evidence from one dependency probe."""

    if any(fragment not in output for fragment in required_fragments):
        raise _ScaffoldCommandError(f"{command} semantic probe failed")


def _preflight_coding_commands(*, parent: Path) -> tuple[str, str]:
    """Verify the Git and ripgrep dialects used by the generated project."""

    resolved: dict[str, str] = {}
    missing: list[str] = []
    for command in ("git", "rg"):
        executable = shutil.which(command)
        if executable is None:
            missing.append(command)
        else:
            resolved[command] = executable
    if missing:
        raise _ScaffoldCommandError("requires these commands on PATH: " + ", ".join(missing))

    with tempfile.TemporaryDirectory(prefix="cayu-scaffold-probe-", dir=parent) as raw:
        probe = Path(raw)
        hooks = probe / "hooks"
        hooks.mkdir()
        git_env = _sanitized_scaffold_git_environment(cwd=probe)
        _run_scaffold_command(
            _safe_git_argv(
                resolved["git"],
                "init",
                "-b",
                "main",
                f"--template={hooks}",
                hooks_dir=hooks,
            ),
            cwd=probe,
            env=git_env,
        )
        (probe / "probe.txt").write_text("cayu scaffold probe\n", encoding="utf-8")
        _run_scaffold_command(
            _safe_git_argv(
                resolved["git"],
                "add",
                "--force",
                "--",
                "probe.txt",
                hooks_dir=hooks,
            ),
            cwd=probe,
            env=git_env,
        )
        _run_scaffold_command(
            _safe_git_argv(
                resolved["git"],
                "-c",
                "user.name=Cayu Scaffold",
                "-c",
                "user.email=scaffold@cayu.local",
                "commit",
                "-m",
                "probe",
                hooks_dir=hooks,
            ),
            cwd=probe,
            env=git_env,
        )
        (probe / "probe.txt").write_text(
            "cayu scaffold semantic probe\n",
            encoding="utf-8",
        )
        (probe / "staged.txt").write_text(
            "cayu staged semantic probe\n",
            encoding="utf-8",
        )
        protected = probe / ".CaYu"
        protected.mkdir()
        (protected / "ignored.txt").write_text(
            "cayu scaffold semantic probe\n",
            encoding="utf-8",
        )
        _run_scaffold_command(
            _safe_git_argv(
                resolved["git"],
                "add",
                "--force",
                "--",
                "staged.txt",
                hooks_dir=hooks,
            ),
            cwd=probe,
            env=git_env,
        )
        git_probes = (
            (
                ("ls-files", "--cached", "-z", "--"),
                ("probe.txt\0", "staged.txt\0"),
            ),
            (
                ("status", "--porcelain=v1", "-z", "--untracked-files=normal", "--"),
                (" M probe.txt\0", "A  staged.txt\0"),
            ),
            (
                (
                    "diff",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--unified=3",
                    "--",
                ),
                ("-cayu scaffold probe", "+cayu scaffold semantic probe"),
            ),
            (
                (
                    "diff",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--cached",
                    "--unified=3",
                    "--",
                ),
                ("staged.txt", "+cayu staged semantic probe"),
            ),
            (
                (
                    "diff",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--numstat",
                    "-z",
                    "--",
                ),
                ("1\t1\tprobe.txt\0",),
            ),
            (
                (
                    "diff",
                    "--no-color",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--cached",
                    "--numstat",
                    "-z",
                    "--",
                ),
                ("1\t0\tstaged.txt\0",),
            ),
        )
        for arguments, required_fragments in git_probes:
            output = _run_scaffold_command(
                _safe_git_argv(
                    resolved["git"],
                    *arguments,
                    hooks_dir=hooks,
                ),
                cwd=probe,
                env=git_env,
            )
            _require_scaffold_probe_evidence(
                output,
                command="git",
                required_fragments=required_fragments,
            )
        command_env = {key: os.environ[key] for key in _SAFE_SCAFFOLD_ENV_KEYS if key in os.environ}
        files_output = _run_scaffold_command(
            [
                resolved["rg"],
                "--no-config",
                "--hidden",
                "--no-require-git",
                "--sort",
                "path",
                "--files",
                "--null",
                "--max-filesize",
                "1048576",
                "--iglob",
                "!.git",
                "--iglob",
                "!**/.git",
                "--iglob",
                "!.git/**",
                "--iglob",
                "!**/.git/**",
                "--iglob",
                "!.cayu",
                "--iglob",
                "!**/.cayu",
                "--iglob",
                "!.cayu/**",
                "--iglob",
                "!**/.cayu/**",
                "--",
                ".",
            ],
            cwd=probe,
            env=command_env,
        )
        _require_scaffold_probe_evidence(
            files_output,
            command="rg",
            required_fragments=("probe.txt\0", "staged.txt\0"),
        )
        if ".CaYu/ignored.txt" in files_output:
            raise _ScaffoldCommandError("rg semantic probe failed")
        rg_probes = (
            (("--files-with-matches", "--null"), ("probe.txt\0",)),
            (
                (
                    "--with-filename",
                    "--line-number",
                    "--null",
                    "--field-match-separator",
                    "|",
                    "--max-columns",
                    "1024",
                    "--max-columns-preview",
                ),
                ("probe.txt", "cayu scaffold semantic probe"),
            ),
            (("--with-filename", "--count-matches", "--null"), ("probe.txt", "1")),
        )
        for mode_arguments, required_fragments in rg_probes:
            output = _run_scaffold_command(
                [
                    resolved["rg"],
                    "--no-config",
                    "--hidden",
                    "--no-require-git",
                    "--sort",
                    "path",
                    "--color",
                    "never",
                    "--max-filesize",
                    "1048576",
                    *mode_arguments,
                    "--ignore-case",
                    "--glob",
                    "probe.txt",
                    "--iglob",
                    "!.git",
                    "--iglob",
                    "!**/.git",
                    "--iglob",
                    "!.git/**",
                    "--iglob",
                    "!**/.git/**",
                    "--iglob",
                    "!.cayu",
                    "--iglob",
                    "!**/.cayu",
                    "--iglob",
                    "!.cayu/**",
                    "--iglob",
                    "!**/.cayu/**",
                    "--",
                    "CAYU SCAFFOLD SEMANTIC PROBE",
                    ".",
                ],
                cwd=probe,
                env=command_env,
            )
            _require_scaffold_probe_evidence(
                output,
                command="rg",
                required_fragments=required_fragments,
            )
            if ".CaYu/ignored.txt" in output:
                raise _ScaffoldCommandError("rg semantic probe failed")
    return resolved["git"], resolved["rg"]


def _populate_scaffold_stage(
    *,
    staging: GuardedTreeStage,
    files: dict[str, str],
    plan: ApplicationPlan,
    hooks_parent: Path,
) -> None:
    """Populate one publisher-owned stage with a complete scaffold."""

    coding_git: str | None = None
    if plan.preset == "coding":
        try:
            LocalWorkspace.require_path_operations_supported()
            coding_git, _ = _preflight_coding_commands(parent=hooks_parent)
        except (RuntimeError, _ScaffoldCommandError, OSError) as exc:
            raise _ScaffoldCodingPreflightError(f"coding preset {exc}") from None
    contents = {relative: content.encode("utf-8") for relative, content in files.items()}
    directories = {"data"}
    if "artifacts" in plan.capabilities:
        directories.add("data/artifacts")
    file_modes: dict[str, int] = {}
    if "memory" in plan.capabilities:
        private_path = "data/memory-evidence.key"
        contents[private_path] = (secrets.token_urlsafe(48) + "\n").encode("utf-8")
        if os.name != "nt":
            file_modes[private_path] = 0o600
    staging.write_tree(
        contents,
        directories=directories,
        file_modes=file_modes,
        file_mode=None,
        directory_mode=None,
        root_mode=staging.publication_root_mode(),
    )
    if plan.preset != "coding":
        return
    assert coding_git is not None
    stage_path = staging._specialized_path()
    with tempfile.TemporaryDirectory(
        prefix="cayu-scaffold-hooks-",
        dir=hooks_parent,
    ) as raw_hooks:
        _initialize_coding_git(
            staging=stage_path,
            files=files,
            git=coding_git,
            hooks=Path(raw_hooks),
            assert_staging_unchanged=staging.capture_owned_identity,
        )
    staging.capture_owned_identity()


def _scaffold_publication_request_digest(
    *,
    files: dict[str, str],
    plan: ApplicationPlan,
) -> str:
    """Bind retry identity to every deterministic scaffold-publication input."""

    directories = {"data"}
    if "artifacts" in plan.capabilities:
        directories.add("data/artifacts")
    directories.update(parent for path in files if (parent := str(Path(path).parent)) != ".")
    payload = {
        "schema_version": 1,
        "plan": plan.as_dict(
            files=tuple(sorted(files)),
            directories=tuple(sorted(directories)),
            private_files=(("data/memory-evidence.key",) if "memory" in plan.capabilities else ()),
        ),
        "files": [[relative, files[relative]] for relative in sorted(files)],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


GENERATED_IMPORTS_START = "# <cayu:generated-imports>"
GENERATED_IMPORTS_END = "# </cayu:generated-imports>"
GENERATED_STARTER_TOOLS_START = "# <cayu:generated-starter-tools>"
GENERATED_STARTER_TOOLS_END = "# </cayu:generated-starter-tools>"
GENERATED_REGISTRATIONS_START = "# <cayu:generated-registrations>"
GENERATED_REGISTRATIONS_END = "# </cayu:generated-registrations>"
GENERATED_AGENT_IMPORTS_START = "# <cayu:generated-agent-imports>"
GENERATED_AGENT_IMPORTS_END = "# </cayu:generated-agent-imports>"
GENERATED_AGENT_CONFIG_START = "# <cayu:generated-agent-config>"
GENERATED_AGENT_CONFIG_END = "# </cayu:generated-agent-config>"
PROVIDER_OVERRIDE_AGENT_HELPER = "_agent_for_provider_override"


_TEST_PY = """from __future__ import annotations

import asyncio

from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu import Message, RunRequest, run_to_completion
from cayu.providers import ModelStreamEvent
from cayu.evals import ScriptedModelProvider

from app import build_app


def test_agent_runs_through_the_runtime() -> None:
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("Agent result."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    )

    async def run_once():
        # Closing the app releases what its sessions allocated, such as a
        # sandbox container, even when a test fails.
        async with build_app(
            provider=provider,
            session_store=InMemorySessionStore(),
            task_store=InMemoryTaskStore(),
        ) as app:
            return await run_to_completion(
                app,
                RunRequest(
                    agent_name="__AGENT_NAME__",
                    messages=[Message.text("user", "Handle this request")],
                ),
            )

    outcome = asyncio.run(run_once())

    assert outcome.ok
    assert outcome.final_text == "Agent result."
    assert len(provider.requests) == 1
"""

_EVAL_PY = """from cayu.evals import (
    EvalCase,
    EvalPlan,
    EvalSuite,
    ScriptedModelProvider,
    SessionCompleted,
    agent_run_eval_target,
)
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore
from cayu import CayuApp, Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity

from app import build_app
from evals.agent_scorer import ExpectedOutput

# Each case's request by case id. evals/private/held-out.toml seals some of them
# for improvement missions on Cayu Cloud; the rest are development cases.
REQUESTS = {
    "returns-output": "Handle this request",
    "returns-output-reworded": "Please take care of this request",
}


def scripted_reply(request):
    return [
        ModelStreamEvent.text_delta("Agent result."),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


# The same reply to every request, so the cases may run in any order or at once.
class ScriptedReply(ScriptedModelProvider):
    def __init__(self) -> None:
        super().__init__(response_factory=scripted_reply)

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        # A reply function is opaque; this names it the same way in every process,
        # so `cayu eval run --processes` admits each worker.
        return ExecutionProfileBehaviorIdentity(
            name="__PROJECT_NAME__.evals.scripted-reply",
            behavior_version="1",
            implementation_version="1",
        )


def build_trial_app() -> CayuApp:
    # Each trial runs in an application of its own, so no case sees another's data.
    return build_app(
        provider=ScriptedReply(),
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
    )


def build_eval() -> EvalPlan:
    suite = EvalSuite(
        id="agent-output",
        cases=[
            EvalCase(
                id=case_id,
                request=RunRequest(
                    agent_name="__AGENT_NAME__",
                    messages=[Message.text("user", text)],
                ),
                # evals/agent_scorer.py defines ExpectedOutput, which Cayu Cloud's
                # evaluator also runs on its own to decide each case.
                assertions=[SessionCompleted(), ExpectedOutput(case_id)],
            )
            for case_id, text in REQUESTS.items()
        ],
    )
    # Cayu Cloud's evaluator decides a case itself only when a workflow runs it; this one
    # runs the agent once per trial.
    target = agent_run_eval_target(
        build_trial_app,
        key="agent-output",
        agent_name="__AGENT_NAME__",
    )
    return EvalPlan(workflow_target=target, suite=suite)
"""

_PYPROJECT = """[project]
name = "__PROJECT_NAME__"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = __RUNTIME_DEPENDENCIES__

# The test tools are in [dependency-groups].dev, which `uv sync` and `uv run`
# install by default. This empty extra keeps `uv sync --extra dev` working for
# tools that still run it.
[project.optional-dependencies]
dev = []

[dependency-groups]
dev = __DEV_DEPENDENCIES__

[tool.cayu]
factory = "app:build_app"
__SERVICE_FACTORY____EVAL_TARGET__
__SERVE_AUTH__[tool.cayu.session_store]
__SESSION_STORE__

[tool.pytest.ini_options]
pythonpath = ["."]

__RUFF_SETTINGS__[tool.uv]
cache-dir = ".cayu/uv-cache"
__UV_SOURCES__"""

_OBJECTIVES_PATH = "cayu-objectives.toml"
_IMPROVEMENT_TOML = f"""[tool.cayu.improvement]
objectives = "{_OBJECTIVES_PATH}"
eval_targets = ["evals.agent:build_eval"]
"""
_OBJECTIVES_TOML = """# What Compass on Cayu Cloud judges proposed changes by, named by
# [tool.cayu.improvement] in pyproject.toml. Every field is explained by
# `uv run --no-sync cayu guide evals-production#objectives-for-compass`.
# Check it with `uv run --no-sync cayu objectives validate`.
schema_version = 1

# The share of decisions granted autonomy that a person still reviews (500 = 5%).
sampled_review_rate_bps = 500

# The suite in evals/agent.py whose results must not regress.
[[correctness_floor]]
suite_id = "__SUITE_ID__"

# This requests edits across the whole implementation. The host checks the boundary.
# If a tool asks a person for approval on every call, add a [[mandatory_controls]]
# entry with tool_name set to its registered name. You can keep the scope below.
[mutable_surfaces]
scope = "whole_agent"
"""

_SERVE_AUTH = f"""# `cayu serve` requires {OPERATOR_USERNAME_VARIABLE} and {OPERATOR_PASSWORD_VARIABLE}
# (HTTP Basic auth) and refuses to start without them. `cayu serve --dev` stays
# open for trusted local development on a loopback host.
[tool.cayu.serve]
auth = "{ENVIRONMENT_OPERATOR_AUTH_TARGET}"

"""

_SERVE_DEPLOYMENT_README = f"""
## Serve a deployment

Without `--dev`, `cayu serve` requires Developer dashboard credentials.
`[tool.cayu.serve].auth` in `pyproject.toml` names
`{ENVIRONMENT_OPERATOR_AUTH_TARGET}`, which reads HTTP Basic
credentials from `{OPERATOR_USERNAME_VARIABLE}` and `{OPERATOR_PASSWORD_VARIABLE}` when the
server starts. If either is unset or empty, the server refuses to start:

```bash
export {OPERATOR_USERNAME_VARIABLE}=operator
export {OPERATOR_PASSWORD_VARIABLE}='replace-with-a-long-random-password'
uv run --no-sync cayu serve --host 0.0.0.0
```

The listener uses plain HTTP; expose it only through a trusted TLS-terminating
proxy. On Cayu Cloud, `cayu cloud init` writes this same `cayu serve` command,
Cloud provides both variables to each Agent, and
`cayu cloud service credentials --application APP` shows them. To use another
identity source, point `auth` at your own auth dependency, for example one built
with `BasicAuth.from_environment(...)` (`uv run --no-sync cayu guide references#server`).
"""

_SERVE_DEPLOYMENT_AGENTS = f"""- Deployed Developer dashboard: `cayu serve` without `--dev` authenticates operators with
  `{OPERATOR_USERNAME_VARIABLE}` and `{OPERATOR_PASSWORD_VARIABLE}` through
  `[tool.cayu.serve].auth` and refuses to start without them. Keep that setting
  unless you replace it with another authentication dependency; never remove it.
"""

_PROVIDER_GUIDE_POINTER = """OpenRouter is a first-class scaffold choice. Fireworks, Baseten, OpenCode Go,
and other compatible endpoints work through Cayu's generic adapter. Run
`uv run --no-sync cayu guide providers#compatible-chat-completions` for exact setup."""

_README = """# __PROJECT_NAME__

__PRESET_OVERVIEW__

## Application structure

Describe the requested job in `agents/agent.py`; update `tests/test_agent.py`
and `evals/agent.py` to prove that behavior. The project factory is `build_app()`
in `app.py`. Run `cayu guide anatomy` for its lifecycle contract.

Run `uv run --no-sync cayu guide authoring#cayu-map` to select another concept only when
the requested behavior requires it. For durable operational changes, start with
`uv run --no-sync cayu guide durable-operations`; it covers propose, authorize, act once,
verify, inspect, and recover. `uv run --no-sync cayu guide references` contains the
package-shipped offline references.

## Setup and prove the project

```bash
uv sync
uv run --no-sync cayu guide anatomy
uv run --no-sync cayu inspect --json
uv run --no-sync cayu check --fail-on warning --json
uv run --no-sync pytest
uv run --no-sync cayu eval run
uv run --no-sync cayu session list
```

__DATABASE_README_PROOF_GUIDANCE__

These commands require no model API key. They prove project construction,
static wiring, a deterministic model response, and its eval.

## Inspect with the Developer dashboard

Cayu's packaged Developer dashboard reads the same durable stores
as the project commands. Start it in a separate terminal:

```bash
uv run --no-sync cayu serve --dev
```

Then open `http://127.0.0.1:8000/cayu/`. The explicit `--dev` flag enables
unauthenticated trusted-local access only. It does not make the Developer dashboard
the application's end-user UI or configure a production deployment.
Project serving also derives Evals project/release identity and uses
__DATABASE_EVALS_STORAGE_GUIDANCE__ automatically. With the normal live
provider configured, open a completed or failed simple session, choose
**Evaluate**, review its assertions, save or approve the captured result, and
start one bounded fresh trial. The generated target reuses the registered specialist
and its ordinary runtime policy; no Evals-specific Python configuration is
required.
Run `uv run --no-sync cayu guide evals-first` for the shortest suite, baseline,
and comparison workflow. Add `cayu guide evals-ai-quality` only after explicitly
choosing judge provider, model, privacy, and same-model policy.
If your agent finishes by calling a tool, see
`uv run --no-sync cayu guide evals-production#portable-trials` to generate
a separate evaluation adapter and test its recording of that answer.
Never mount it with unauthenticated open access on a public listener;
client-IP checks are not authentication. Public or deployed Developer
dashboard access requires an authenticated access policy.
__SERVE_DEPLOYMENT_README__
## Run with a live provider

Provider intent is explicit. This scaffold defaults to `__PROVIDER_DISPLAY__`;
override it with `CAYU_PROVIDER=openai`, `anthropic`, `openrouter`, `cayu-gateway`, or
`openai-subscription`. API-key variables authenticate that choice and never
select it automatically.

`configuration/settings.py` reads these variables from the process environment;
the project doesn't load a `.env` file itself. To keep them in `.env`, which
`.gitignore` excludes, add `--env-file .env` to `uv run`, for example
`uv run --no-sync --env-file .env python run.py --message "YOUR REQUEST"`.
Variables already set in the shell take precedence.

__PROVIDER_GUIDE_POINTER__

OpenAI Platform API:

```bash
export CAYU_PROVIDER=openai
export OPENAI_API_KEY=sk-...
uv run --no-sync python run.py --message "YOUR REQUEST"
```

Set `OPENAI_BASE_URL` to send these requests to an OpenAI-compatible Responses
endpoint instead, as the OpenAI SDK does; `configuration/settings.py` reads it.
Plain `http://` is accepted only for localhost.

Anthropic API:

```bash
export CAYU_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...
uv run --no-sync python run.py --message "YOUR REQUEST"
```

OpenRouter (the model slug is always explicit):

```bash
export CAYU_PROVIDER=openrouter
export OPENROUTER_API_KEY=sk-or-...
export CAYU_MODEL=vendor/model
uv run --no-sync python run.py --message "YOUR REQUEST"
```

Optional `OPENROUTER_HTTP_REFERER` and `OPENROUTER_APP_TITLE` values add
OpenRouter attribution headers. Set `OPENROUTER_ROUTER_METADATA=enabled` to
retain only bounded routing evidence; free-form pipeline and attempt data is
never persisted. Put OpenRouter routing controls such as `provider.order`,
`provider.allow_fallbacks`, `provider.require_parameters`, `provider.zdr`, and
`provider.data_collection` in `AgentSpec.provider_options["openrouter"]`.

Cayu Gateway uses `author/model` IDs and defaults to `openai/gpt-6-luna` in new projects.
To run locally with an explicit endpoint, set the Gateway address and key.

```bash
export CAYU_PROVIDER=cayu-gateway
export CAYU_GATEWAY_BASE_URL=https://YOUR_GATEWAY/v1
export CAYU_GATEWAY_API_KEY=YOUR_KEY
uv run --no-sync python run.py --message "YOUR REQUEST"
```

Gateway owns balances and spending caps. Runtime's local cost estimates remain
execution safeguards. Run `cayu guide providers#cayu-gateway` for reported usage
and authenticated generation lookup.

Your own ChatGPT subscription for local testing:

```bash
uv run --no-sync cayu auth openai login
CAYU_PROVIDER=openai-subscription uv run --no-sync python run.py --message "YOUR REQUEST"
```

Subscription mode selects `gpt-6-luna` by default. Set `CAYU_MODEL` if your plan
offers a different model. A provider failure prints the provider's explanation
with credentials removed; add `--show-provider-errors` for the full error record.

This experimental path is intended for the subscription holder's own local
development and evaluation. It is not intended for production, customer-facing
or multi-user services, credential sharing, resale, or bypassing plan limits.
For production, use the OpenAI Platform API or another officially supported
provider. Run `uv run --no-sync cayu guide providers#openai-subscription` for the local
support boundary.

If your Cayu Cloud installation runs the Gateway and you deploy without a provider
of your own, Cloud sets `CAYU_PROVIDER=cayu-gateway` and supplies the Gateway's
address and key.

__MODEL_SELECTION_README__

Change run limits and retries on the Agent's Settings page.

`--agent` is optional while this is the only registered specialist. The checked-in
`AGENTS.md` is the local instruction surface for coding agents.
"""

_RUN_PY = """from __future__ import annotations

from cayu.entrypoint import run_project_entrypoint

from app import build_app, validate_run_configuration


def main(argv: list[str] | None = None) -> int:
    return run_project_entrypoint(
        build_app,
        argv,
        validate_run=validate_run_configuration,
    )


if __name__ == "__main__":
    raise SystemExit(main())
"""

_AGENTS_MD = (
    "# Coding-agent instructions\n\n"
    + identity_markdown()
    + """
__AGENT_OWNERSHIP__

## Jobs that wait, approve, or spend

If the job waits for a person or an outside reply, needs approval before a side
effect, sends reminders or expires requests, or must cap model spending, read
`uv run --no-sync cayu guide long-running` first. It names the Cayu part for
each pattern and the restart test that proves it.

## When the user asks for...

Users describe product behavior, not Cayu concepts. Before writing a tool, a
client or a table, look for an existing Cayu part in this table,
`uv run --no-sync cayu guide references` and the `cayu` package's exports.
Before adding a status column, a retry loop or a delivery marker, ask: if the
worker dies after the effect and before the next database write, which Cayu
record says what happened? If the answer is a column of your own, use the part
that keeps that record instead.

| The user asks for | Use | Read |
| --- | --- | --- |
| A chat, follow-up questions, "remember what I said" | Keep `outcome.session_id`, then `run_to_completion(app, ResumeRequest(session_id=..., messages=[...]))`. A new `RunRequest` always starts an empty conversation. | `cayu guide references#sessions` |
| Approval before the agent acts, "let me confirm first" | __EXTERNAL_APPROVAL_GENERATOR__. Listed external tools pause for approval under `policies/tools.py`; resolve pauses on the Developer dashboard's Pending page. Do not build a separate approve button or approval table. | `cayu guide durable-operations` |
| Changes that wait for a person once a mail, web page or other outside text was read | `TaintAwareToolPolicy` from `cayu.tools`: name the reading tools and the tools that change something. Its labels last with the session, across runs and processes. Do not keep a flag of your own or scan the events. When the conversation must go on while a change waits, set `decision=ToolPolicyDecision.HOLD`. | `cayu guide outside-text` |
| Approval for a call your own code decides on, and where it stands | Set the agent's tool policy to require approval for the tool first: `app.propose_tool_call(...)` raises the call without a model turn, and a call the policy allows runs at once. `app.read_tool_call_proposal(session_id)` reads where it stands. For the same question on every pass, `app.propose_tool_call_once(..., subject=...)` returns the current proposal and asks only when there is none. Do not keep a pending or approved column of your own. | `cayu guide long-running#approval-without-a-model-turn` |
| Telling a person something needs attention, with nothing to approve | `app.raise_notice(key, title, ...)` puts it in Cayu's Inbox, once per key; `app.resolve_notice(key)` takes it out. Do not build a warnings table or banner state. | `cayu guide human-attention` |
| The agent asking the user a question mid-task | The `ask_user` tool, a durable user-input pause | `cayu guide references#approvals` |
| Structured data back (JSON, fields, a list) | `RunRequest(structured_output=StructuredOutputSpec(...))`, then `outcome.structured_output.output`. Do not parse JSON out of `final_text`. | `cayu guide structured-output` |
| A new capability: call an API, read data, compute | A Cayu part when one exists (the rows here, `cayu.tools`, `cayu.connectors`); otherwise a typed tool with a declared `ToolEffect` | `cayu guide references#domain-tool` |
| The current date or time, in a timezone | The agent already has `current_time`; your own tools call `ctx.now()`, which follows the app's clock in tests. Do not call `datetime.now()` in a tool or put the date in the prompt. | `cayu guide tool-effects#the-current-time` |
| Reading a web page | `cayu.tools.WebFetchTool`: public HTTPS only, each redirect hop admitted, a bounded result, HTML turned into text and marked untrusted. Pass a `WebFetchHttpTransport` to change how it fetches. Do not put an HTTP client in a tool of your own. For your own code, give its HTTPX client `cayu.egress.PublicHttpTransport`, or use `cayu.egress.fetch_hops` for a site audit that records every hop. | `cayu guide references#public-pages` |
| Posting to GitHub once (a comment, an issue, a pull request review, a reply in a review thread), with a dry run | `comment_once`, `file_issue_once`, `review_once` and `reply_once` from `cayu.connectors.github` look for a hidden `Marker` before they write. GitHub lists a new write a few seconds late, so keep the comment id or issue number a call returns and pass it as `known=` when another process may retry at once. `GitHubClient.read_only_view()` refuses writes for a dry run and lists them in `refused`. Do not keep sent flags, scan comments by hand, or branch around each write. | `cayu guide durable-service-tools` |
| A side effect that must happen once even if the worker dies (a message, a payment, any outside call) | `task_steps(step_store, task).act_once(step, act, reconcile=...)` from `cayu.tasks` claims the step before the effect and asks `reconcile` after a lost worker; for one of the agent's tools, called by your code, `app.run_tool_call_once(agent, tool, arguments, session_id=...)`; for a model run, `run_once(app, RunRequest(session_id=...))` from `cayu.sessions` with a session id built from the task, not a random one. Do not add status rows or resume flags. | `cayu guide lost-worker` |
| A web UI that shows progress or live results | `mount_cayu(...)` and `connect()` from the served `client.js`. Do not poll on a fixed timer. | `cayu guide app-ui` |
| Work that runs in the background or later | `TaskStore`, dispatcher and worker, run as a `[tool.cayu.workers]` entry (`cayu worker NAME`), not only inside the web server | `cayu guide references#background-work` |
| Reminders, chasing, or expiry ("remind after 24 hours", "expire after a week") | A one-shot task with `available_at` and `TaskSchedulePolicy`, run by `run_task_worker`. Do not write a polling loop over timestamps. | `cayu guide long-running#timers` |
| A job on a timetable ("every morning", "every hour") that people can also start now | `TaskSeries` with `series_task_handler` from `cayu.tasks`, or a `[[schedules]]` entry on Cayu Cloud (`cayu cloud schedule run NAME --application AGENT` starts one now). Declare the job with `app.register_task_type(...)` so `cayu task create TYPE --operation-id ID` queues it on a running agent; repeat the same id and input to retry that request. Do not parse cron or write a sleep loop. | `cayu guide long-running` |
| A "check now" button, or a timer of your own, that must not queue work already waiting or running | `create_task_unless_active(task_store, TaskCreate(...), key=KEY)` from `cayu.tasks` returns the unfinished task or queues one. For one event that must never run again after it completed, `create_task_once`. Do not list active tasks before creating one. | `cayu guide authoring#durable-work` |
| Run history, the last run, "did it fail?" | The task record: `task_store.latest_tasks(TaskQuery(...), by="input.KEY")`, `cayu task list`, `cayu task latest`, and the web app's Task runs page where the preset has one. Do not keep a runs table that copies status, times and errors. | `cayu guide references#background-work` |
| Settings an operator changes without a deploy | `ManagedSetting` from `cayu.managed_settings`, declared with `app.declare_settings(...)` and read with `app.managed_setting_value(key)`. Choose `applies=` per setting (`restart`, `next_session` or `live`); use `live` only when the next session or a restart is too late. Do not build a settings table. | `cayu guide application-anatomy` |
| Remembering facts across conversations | The knowledge tools (remember, search) | `cayu guide references#knowledge` |
| Knowledge that stays true, notes that go stale, "is this still right?" | Say what each entry rests on and register checks with `app.knowledge_checks.register(...)`; people find flagged entries with `cayu knowledge flags list`. Do not build a staleness job or an "outdated" column. | `cayu guide knowledge-upkeep#register-a-check` |
| Running a fixed command or parsing files in isolation | `cayu new NAME --execution docker` on the agent preset: a hardened per-session sandbox your tools reach with `require_sandbox_runner(ctx)`. Don't switch to the coding preset for this. | `cayu guide references#environments` |
__CODING_CONVERSION_ROW__| Another agent for a sub-task | Subagent tools | `cayu guide references#subagents` |
| Spending or usage limits | Budgets and run limits | `cayu guide references#cost-control` |
| Paying less for prompts the agent repeats (prompt caching) | On by default through Cayu Gateway: `GatewayProvider` sends one prompt cache key per model, tools and system prompt, so the turns of a session and many one-call sessions with the same instructions share a cache. Writing a cached prefix costs more than plain input (1.25x on Claude) and each reuse within the cache's lifetime much less; `GatewayProvider(prompt_cache_key=False)` turns it off for an agent whose calls never repeat a prefix. Keep instructions and tools the same from call to call and put what changes last. | `cayu guide providers#cayu-gateway` |
| Showing what the agent spent, a daily or monthly cap | `app.get_sessions_cost(EventQuery(...), pricing)`, priced by `default_price_book()` from `cayu.budgets`, or by `await GatewayPrices(provider).priced()` from `cayu.providers` when the model runs through Cayu Gateway. For a cap across the agent's sessions, put `BudgetLimit.usd(amount, scope="agent", key=agent_name, pricing=pricing, window=BudgetWindow.calendar(period="day"))` in the app's `BudgetPolicy` (`"month"` for a monthly cap); the default scope caps each session on its own. Do not keep your own price list or spend table. | `cayu guide references#cost-control` |
| Large files, transcripts, generated reports | An `ArtifactStore` from `cayu.artifacts`; keep the artifact id in your own rows. For a tool's result, `cayu.tools.terminal_payload_limit(spec.max_terminal_payload_bytes)` is the largest Cayu keeps. Do not store blobs in the application database or copy a size number. | `cayu guide references#artifacts` |
| Keeping secrets out of logs, notes or captured command output | `cayu.vaults.SecretRedactor(secrets).redact_text(...)`, or `app.redact_json(...)` with the app's own secrets. Do not write your own masking. | `cayu guide references#secrets-egress` |
| Separate organizations (client firms, households) sharing one deployment, each with several people who sign in and see only their own organization's data; not your own customers or users, who are each one person | `cayu new NAME --preset b2b`: the web app with organizations and member sign-in | `cayu guide b2b` |
| A product whose own frontend or other systems call the agent over an authenticated API for their end users | `cayu new NAME --preset service` | `cayu guide references#server` |

Run every `cayu guide` command as `uv run --no-sync cayu guide ...`.

Use the Cayu Map to choose only the concepts the job needs:
`uv run --no-sync cayu guide authoring#cayu-map`. If the job observes, proposes, authorizes,
executes, verifies, or recovers an operational change, read the runnable paved
path first: `uv run --no-sync cayu guide durable-operations`.

If another capability is required, use the smallest package-shipped reference
from `uv run --no-sync cayu guide references`.

__PROVIDER_GUIDE_POINTER__

This scaffold is for local development. Deployment is a separate task.

## Running on Cayu Cloud

`uv run --no-sync cayu cloud init` writes `cayu-cloud.toml` and
`uv run --no-sync cayu cloud deploy` deploys it. On Cayu Cloud the web process
sleeps when it has been idle and wakes on the next request, and nothing it
started runs while it sleeps. Put work that must keep going without requests
(polling, task workers, timers, watchers) in `[tool.cayu.workers]`, which runs
as the Agent's `[worker]`, and work on a timetable in `[[schedules]]`. A worker
whose entrypoint returns `run_task_worker_until_idle`'s result when
`worker_until_idle_requested()` is true can get `--until-idle` (`cayu cloud init`
says when it does and why not), and Cayu Cloud then
starts it only when its tasks are due, so an idle Agent costs nothing. Don't try to stop the web process from sleeping in the
manifest: `idle_timeout_seconds` can't turn sleep off.

If people outside your own team will use the application, do not improvise
product authorization around raw Cayu routes. When people from separate
organizations share one deployment, regenerate with `cayu new NAME --preset b2b`;
when your own product or other systems call the agent over an API, use
`cayu new NAME --preset service` or adopt Cayu's maintained service contract.

## Project commands

- Setup: `uv sync` (it installs the test tools in the `dev` dependency group).
__DATABASE_AGENTS_PROOF_GUIDANCE__
- Application contract: `uv run --no-sync cayu guide anatomy`.
- Authoring details: `uv run --no-sync cayu guide authoring`.
- Inspect/check: `uv run --no-sync cayu inspect --json` and
  `uv run --no-sync cayu check --fail-on warning --json`.
- Hermetic proof: `uv run --no-sync pytest` and `uv run --no-sync cayu eval run`.
- Local Developer dashboard: run `uv run --no-sync cayu serve --dev` in a separate
  terminal and open `http://127.0.0.1:8000/cayu/`. This is not the application's
  end-user UI or a production server configuration.
__SERVE_DEPLOYMENT_AGENTS__- First Developer dashboard evaluation: `uv run --no-sync cayu guide evals-first`.
- Never mount it with `OpenAccess()` on a public listener.
- Client-IP and forwarded-header checks are not authentication. Use
  `AuthenticatedAccess(...)` for any public or deployed Developer dashboard.
- Live execution: `uv run --no-sync python run.py --message "USER REQUEST"` after configuring a
  provider in `app.configured_provider()`.

Use public `cayu` imports and public CLI JSON only. Do not depend on Cayu source,
private symbols, or import-time application construction.

If the job truly needs a tool, read `cayu guide tool-effects`; every tool must
declare `ToolEffect`, and effect metadata does not authorize execution. Every
custom tool, including read-only ones, also needs
`execution_profile_identity=ExecutionProfileBehaviorIdentity(name=..., behavior_version="1", implementation_version="1")`
in its class-level `ToolSpec`: without it, paused or resumed sessions fail with
`ExecutionProfileMismatchError ... tool_implementations` as soon as the tool set
changes. Bump `behavior_version` when a tool's behavior changes. A
`ScriptedModelProvider` proves handling of predetermined calls, not prompt
comprehension or live model behavior. A custom tool's result reaches the model
only through its `content`, never its `structured` data: assert on
`model_facing_text(provider.requests[i])` to check what the real model would read.

For the starter's first real tool, run
`uv run --no-sync cayu generate tool TOOL_NAME --agent __AGENT_NAME__ --effect EFFECT`.
Then replace the generated sample schema, implementation, test, and eval with
domain behavior; `cayu check` keeps the tracer-bullet warning active until the
explicit authoring marker is removed.
"""
)

_SERVICE_SETTINGS_APPEND = '''


def configured_product_auth_tokens_json() -> str | None:
    """Return the serialized product-token mapping without interpreting secrets."""

    return os.environ.get("PRODUCT_AUTH_TOKENS_JSON")


def configured_operator_bearer_token() -> str | None:
    """Return the configured operator credential for service authentication."""

    return os.environ.get("CAYU_OPERATOR_BEARER_TOKEN")
'''


_SERVICE_PY = '''"""Maintained public-service factory for __PROJECT_NAME__."""

from __future__ import annotations

import hmac
import json
import re
from typing import Literal

from fastapi import HTTPException, Request

from cayu.providers import ModelProvider
from cayu.runtime import close_on_failure
from cayu.sessions import SessionStore
from cayu.tasks import TaskStore
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    DevelopmentProductAccess,
    OpenAccess,
    OperatorAccess,
    PlaceholderOperatorAccess,
    PlaceholderProductAccess,
    ProductOperationStore,
    ProductPrincipal,
    ProjectControlPlaneContext,
    ServerAccessConfig,
    ServiceMode,
    create_agent_service,
)

from app import build_app
from configuration.settings import (
    configured_operator_bearer_token,
    configured_product_auth_tokens_json,
)
from configuration.storage import build_stores
from knowledge.retrieval import build_knowledge_scope

_BEARER_TOKEN_RE = re.compile(r"[-A-Za-z0-9._~+/]+=*", flags=re.ASCII)
_MAX_BEARER_TOKEN_CHARS = 4096


def _validated_bearer_token(value: object) -> str | None:
    if (
        type(value) is not str
        or len(value) > _MAX_BEARER_TOKEN_CHARS
        or _BEARER_TOKEN_RE.fullmatch(value) is None
    ):
        return None
    return value


def _bearer_token(request: Request) -> str | None:
    authorization = request.headers.get("authorization", "")
    scheme, separator, token = authorization.partition(" ")
    if separator != " " or scheme.lower() != "bearer":
        return None
    return _validated_bearer_token(token)


async def _development_product_auth(request: Request) -> ProductPrincipal:
    tenant = request.headers.get("x-cayu-dev-tenant")
    subject = request.headers.get("x-cayu-dev-subject")
    if not tenant or not subject:
        raise HTTPException(
            status_code=401, detail="Development identity headers required."
        )
    return ProductPrincipal(tenant_id=tenant, subject_id=subject)


def _configured_product_principals() -> (
    dict[str, ProductPrincipal] | Literal["unset", "malformed"]
):
    """The configured product tokens, or why there are none (never their values)."""

    raw = configured_product_auth_tokens_json()
    if not raw:
        return "unset"
    try:
        configured = json.loads(raw)
    except json.JSONDecodeError:
        return "malformed"
    if type(configured) is not dict or not configured:
        return "malformed"
    principals: dict[str, ProductPrincipal] = {}
    try:
        for raw_token, raw_principal in configured.items():
            token = _validated_bearer_token(raw_token)
            if token is None or type(raw_principal) is not dict:
                return "malformed"
            principals[token] = ProductPrincipal.model_validate(raw_principal)
    except (TypeError, ValueError):
        return "malformed"
    return principals


def _production_product_access():
    configured = _configured_product_principals()
    if isinstance(configured, str):
        return PlaceholderProductAccess(
            settings=("PRODUCT_AUTH_TOKENS_JSON",), reason=configured
        )

    async def authenticate(request: Request) -> ProductPrincipal:
        token = _bearer_token(request)
        matched = next(
            (
                principal
                for candidate, principal in configured.items()
                if token is not None and hmac.compare_digest(token, candidate)
            ),
            None,
        )
        if matched is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return matched

    return AuthenticatedProductAccess(dependency=authenticate)


def _production_operator_access() -> ServerAccessConfig | PlaceholderOperatorAccess:
    raw_token = configured_operator_bearer_token()
    if not raw_token:
        return PlaceholderOperatorAccess(settings=("CAYU_OPERATOR_BEARER_TOKEN",))
    configured_token = _validated_bearer_token(raw_token)
    if configured_token is None:
        return PlaceholderOperatorAccess(
            settings=("CAYU_OPERATOR_BEARER_TOKEN",), reason="malformed"
        )
    product_principals = _configured_product_principals()
    if (
        not isinstance(product_principals, str)
        and configured_token in product_principals
    ):
        # Customer credentials must never grant operator-plane access.
        return PlaceholderOperatorAccess(
            settings=("CAYU_OPERATOR_BEARER_TOKEN",), reason="reused"
        )

    async def authenticate(request: Request):
        token = _bearer_token(request)
        if token is None or not hmac.compare_digest(token, configured_token):
            raise HTTPException(
                status_code=401, detail="Developer dashboard authentication required."
            )
        return {"subject": "configured-operator"}

    return AuthenticatedAccess(dependency=authenticate)


def build_service(
    *,
    mode: ServiceMode,
    project_context: ProjectControlPlaneContext | None = None,
    provider: ModelProvider | None = None,
    session_store: SessionStore | None = None,
    task_store: TaskStore | None = None,
    product_store: ProductOperationStore | None = None,
    product_access=None,
    operator_access: OperatorAccess | None = None,
):
    """Build the one service used by serving, checks, docs, and security tests.

    Cayu's product operation store is the product authorization boundary. It
    lives in the configured database beside the session and task stores:
    CAYU_DATABASE_URL selects PostgreSQL, which several service processes can
    share, and local development uses SQLite at data/cayu.db.
    """

    mode = ServiceMode(mode)
    stores = build_stores(
        session_store=session_store,
        task_store=task_store,
        knowledge_scope=build_knowledge_scope(),
        product_store=product_store,
        product_operations=True,
    )
    # Until the service exists, nothing else closes the stores opened above, so
    # they close here if build_app() or create_agent_service() raises.
    with close_on_failure(stores.configured):
        app = build_app(
            provider=provider,
            session_store=stores.session_store,
            task_store=stores.task_store,
            knowledge_store=stores.knowledge_store,
            # The app closes the stores opened here when the service shuts
            # down; stores injected into build_service() stay with their caller.
            owned_resources=() if stores.configured is None else (stores.configured,),
        )
        selected_product_access = (
            product_access
            if product_access is not None
            else (
                DevelopmentProductAccess(dependency=_development_product_auth)
                if mode is ServiceMode.DEVELOPMENT
                else _production_product_access()
            )
        )
        selected_operator_access = (
            operator_access
            if operator_access is not None
            else (
                OpenAccess()
                if mode is ServiceMode.DEVELOPMENT
                else _production_operator_access()
            )
        )
        return create_agent_service(
            app,
            agent_name="__AGENT_NAME__",
            mode=mode,
            project_context=project_context,
            product_access=selected_product_access,
            operator_access=selected_operator_access,
            product_store=stores.product_store,
            # The longest one operation may run, from when it starts (queue wait
            # excluded) to its finish; past it the run stops and the operation fails
            # as timed out. An agent job with many model and tool calls can take tens
            # of minutes, so this allows an hour. Raise it for longer jobs; set None
            # only to allow unbounded execution deliberately.
            execution_timeout_s=3600,
        )
'''

_SERVICE_SECURITY_TEST_PY = """from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version

import pytest
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient

from cayu.sessions import (
    CHECKPOINT_SCHEMA_VERSION_KEY,
    CURRENT_CHECKPOINT_SCHEMA_VERSION,
    InMemorySessionStore,
    InteractionStatus,
    InteractionSummaryEvidence,
    InvocationOrigin,
    InvocationOriginTrust,
    SessionIdentity,
    SessionInvocationBinding,
    TaskExecutionSource,
)
from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
)
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskInvocationSnapshot, TaskStatus
from cayu.runtime import LoopPolicy
from cayu.providers import ModelStreamEvent
from cayu.evals import ScriptedModelProvider
from cayu.vaults import SecretRedactor
from cayu.storage import (
    SQLiteProductOperationStore,
    SQLiteSessionStore,
    SQLiteTaskStore,
)
from cayu.tools import ToolCapabilityCeiling
from cayu.build_provenance import current_runtime_build_provenance
from cayu.sessions import ActiveInvocationExecutionProfile, AdmitInvocationCommand
from cayu.runtime._checkpoint_store import runtime_checkpoint_session_store
from cayu.runtime import _execution_profile_admission as execution_profile_admission
from cayu.runtime._invocation_lifecycle import invocation_checkpoint_state_sha256
from cayu.sessions.requests import run_request_with_task_invocation
from cayu.tasks.creation import task_create_with_runtime_invocation
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    BasicAuth,
    ProductOperation,
    ProductPrincipal,
    ServiceMode,
    create_agent_service,
)

from service import build_service


@contextmanager
def product_database(store):
    # Inspect or fault the runtime product store's SQLite table directly.
    connection = sqlite3.connect(store.path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def product_request_fingerprint(request_text: str, *, agent_name: str) -> str:
    encoded = json.dumps(
        {
            "agent_name": agent_name,
            "request": request_text,
            "schema_version": 1,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def product_task_create(operation: ProductOperation, *, agent_name: str) -> TaskCreate:
    return task_create_with_runtime_invocation(
        TaskCreate(
            task_id=operation.task_id,
            type="public_agent_operation",
            session_id=operation.session_id,
            assigned_agent_name=agent_name,
        ),
        source=TaskExecutionSource.PRODUCT_OPERATION,
        verified_origin=InvocationOrigin(
            trust=InvocationOriginTrust.SERVER_VERIFIED,
            subject=operation.subject_id,
            tenant=operation.tenant_id,
        ),
    )


def profiled_session_identity(
    app: CayuApp,
    *,
    agent_name: str,
    provider_name: str,
    model: str,
    task_id: str,
    invocation_loop_policies: tuple[LoopPolicy, ...] = (),
) -> SessionIdentity:
    # Mirror the runtime-owned identity for this manually seeded resume fixture.
    runtime_version = version("cayu")
    runtime_build_provenance = current_runtime_build_provenance()
    registered_agent = app._agents[agent_name]
    run_request = app._with_application_run_defaults(
        RunRequest(agent_name=agent_name, task_id=task_id, messages=[])
    )
    engine = app._session_engine
    invocation_loop_policy_identities = tuple(
        policy.execution_profile_identity for policy in invocation_loop_policies
    )
    return SessionIdentity(
        provider_name=provider_name,
        model=model,
        runtime_name="cayu",
        runtime_version=runtime_version,
        runtime_build_provenance=runtime_build_provenance,
        execution_profile=execution_profile_admission.resolve_execution_profile_identity(
            registered_agent=registered_agent,
            runtime_name="cayu",
            runtime_version=runtime_version,
            runtime_build_provenance=runtime_build_provenance,
            provider_name=provider_name,
            model=model,
            durable_system_prompt=registered_agent.spec.system_prompt,
            redactor=app._secret_redactor,
            process_identity=app._execution_profile_process_identity,
            runtime_hooks=engine._runtime_hooks,
            loop_policies=engine._loop_policies,
            loop_policy_identities=engine._loop_policy_execution_profile_identities,
            invocation_loop_policies=invocation_loop_policies,
            invocation_loop_policy_identities=invocation_loop_policy_identities,
            invocation_loop_policy_instance_identities=(
                engine._execution_profile_continuation.request_loop_policy_instance_identities(
                    invocation_loop_policies
                )
            ),
            registered_provider=app._provider_registry.registrations.get(provider_name),
            finalization=execution_profile_admission.model_finalization_material(
                max_steps=run_request.max_steps,
                limits=run_request.limits,
                retry_policy=app.config.run.retry_policy,
            ),
        ),
    )


async def customer_auth(request: Request) -> ProductPrincipal:
    principals = {
        "Bearer customer-a": ProductPrincipal(tenant_id="tenant-a", subject_id="alice"),
        "Bearer customer-b": ProductPrincipal(tenant_id="tenant-b", subject_id="bob"),
    }
    principal = principals.get(request.headers.get("authorization", ""))
    if principal is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return principal


def assembled_service(tmp_path, provider=None):
    provider = provider or ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("allow-listed answer"),
            ModelStreamEvent.completed(
                {"finish_reason": "stop", "provider_body": "provider-body-sentinel"}
            ),
        ]
    )
    store = SQLiteProductOperationStore(str(tmp_path / "product.db"))
    service = build_service(
        mode=ServiceMode.PRODUCTION,
        provider=provider,
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        product_store=store,
        product_access=AuthenticatedProductAccess(dependency=customer_auth),
        operator_access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="operator-secret")
        ),
    )
    return service, store, provider


def test_anonymous_denial_and_authorized_happy_path(tmp_path) -> None:
    service, _store, _provider = assembled_service(tmp_path)
    client = TestClient(service.asgi_app)
    assert client.post("/api/operations", json={"request": "work"}).status_code == 401
    response = client.post(
        "/api/operations",
        headers={"Authorization": "Bearer customer-a", "Idempotency-Key": "one"},
        json={"request": "work"},
    )
    assert response.status_code == 201
    assert response.json()["status"] == "completed"
    assert response.headers["cache-control"] == "private, no-store"
    assert client.get(f"/api/operations/{response.json()['id']}").status_code == 401


def test_invalid_request_is_rejected_without_a_durable_reservation(tmp_path) -> None:
    service, store, provider = assembled_service(tmp_path)
    client = TestClient(service.asgi_app, raise_server_exceptions=False)
    response = client.post(
        "/api/operations",
        headers={"Authorization": "Bearer customer-a", "Idempotency-Key": "invalid"},
        json={"request": "   "},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid product request."}
    assert response.headers["cache-control"] == "private, no-store"

    duplicate = client.post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-a",
            "Content-Type": "application/json",
            "Idempotency-Key": "duplicate",
        },
        content=b'{"request":"first","request":"second"}',
    )
    assert duplicate.status_code == 400
    assert duplicate.json() == {"detail": "Invalid product request."}

    oversized = client.post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-a",
            "Content-Type": "application/json",
            "Idempotency-Key": "oversized",
        },
        content=b'{"request":"' + (b"x" * (1024 * 1024)) + b'"}',
    )
    assert oversized.status_code == 413
    assert oversized.json() == {
        "detail": "Product request exceeds the server byte limit."
    }
    assert oversized.headers["cache-control"] == "private, no-store"
    assert provider.requests == []
    with product_database(store) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM cayu_product_operations"
            ).fetchone()[0]
            == 0
        )

    with pytest.raises(ValueError):
        asyncio.run(
            store.reserve(
                tenant_id="tenant-a",
                subject_id="test-subject",
                idempotency_key="invalid-direct",
                request_fingerprint="invalid-fingerprint",
                public_id="op_invalid",
                work_id="work_invalid",
                session_id="session_invalid",
                task_id="task_invalid",
                request_text="   ",
            )
        )
    with product_database(store) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM cayu_product_operations"
            ).fetchone()[0]
            == 0
        )


@pytest.mark.parametrize(
    "configured_product_tokens",
    [
        '{"customer-token":null}',
        '{"tøk":{"tenant_id":"tenant-a","subject_id":"alice"}}',
    ],
)
def test_malformed_product_auth_configuration_fails_closed(
    tmp_path,
    monkeypatch,
    configured_product_tokens,
) -> None:
    monkeypatch.setenv("PRODUCT_AUTH_TOKENS_JSON", configured_product_tokens)
    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "operator-token")
    service = build_service(
        mode=ServiceMode.PRODUCTION,
        provider=ScriptedModelProvider([]),
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        product_store=SQLiteProductOperationStore(str(tmp_path / "invalid-product.db")),
    )

    assert service.manifest.product_access == "placeholder"
    assert service.manifest.operator_access == "authenticated"
    client = TestClient(service.asgi_app, raise_server_exceptions=False)
    response = client.post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-token",
            "Idempotency-Key": "invalid-auth",
        },
        json={"request": "work"},
    )
    assert response.status_code == 503
    assert (
        client.get(
            "/cayu/", headers={"Authorization": "Bearer operator-token"}
        ).status_code
        == 200
    )


def test_malformed_operator_auth_configuration_fails_closed(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(
        "PRODUCT_AUTH_TOKENS_JSON",
        '{"customer-token":{"tenant_id":"tenant-a","subject_id":"alice"}}',
    )
    monkeypatch.setenv("CAYU_OPERATOR_BEARER_TOKEN", "øperator-token")
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("allow-listed answer"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    )
    service = build_service(
        mode=ServiceMode.PRODUCTION,
        provider=provider,
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        product_store=SQLiteProductOperationStore(
            str(tmp_path / "invalid-operator.db")
        ),
    )

    assert service.manifest.product_access == "authenticated"
    assert service.manifest.operator_access == "placeholder"
    client = TestClient(service.asgi_app, raise_server_exceptions=False)
    response = client.post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-token",
            "Idempotency-Key": "valid-product",
        },
        json={"request": "work"},
    )
    assert response.status_code == 201
    assert client.get("/cayu/").status_code == 503


def test_explicit_falsy_dependencies_are_not_replaced(tmp_path) -> None:
    class FalsyProductAccess(AuthenticatedProductAccess):
        def __bool__(self) -> bool:
            return False

    class FalsyOperatorAccess(AuthenticatedAccess):
        def __bool__(self) -> bool:
            return False

    class FalsyProductStore(SQLiteProductOperationStore):
        def __bool__(self) -> bool:
            return False

    class FalsySessionStore(InMemorySessionStore):
        def __bool__(self) -> bool:
            return False

    class FalsyTaskStore(InMemoryTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __bool__(self) -> bool:
            return False

    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("allow-listed answer"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    )
    product_store = FalsyProductStore(str(tmp_path / "falsy-product.db"))
    session_store = FalsySessionStore()
    task_store = FalsyTaskStore()
    service = build_service(
        mode=ServiceMode.PRODUCTION,
        provider=provider,
        session_store=session_store,
        task_store=task_store,
        product_store=product_store,
        product_access=FalsyProductAccess(dependency=customer_auth),
        operator_access=FalsyOperatorAccess(
            dependency=BasicAuth(username="operator", password="operator-secret")
        ),
    )

    assert service.product_store is product_store
    assert service.cayu_app.session_store is session_store
    assert service.cayu_app.task_store is task_store
    client = TestClient(service.asgi_app)
    assert (
        client.post(
            "/api/operations",
            headers={"Authorization": "Bearer customer-a", "Idempotency-Key": "falsy"},
            json={"request": "work"},
        ).status_code
        == 201
    )
    assert client.get("/cayu/", auth=("operator", "operator-secret")).status_code == 200


def test_cross_tenant_enumeration_and_mutation_are_denied(tmp_path) -> None:
    service, store, _provider = assembled_service(tmp_path)
    client = TestClient(service.asgi_app)
    created = client.post(
        "/api/operations",
        headers={"Authorization": "Bearer customer-a", "Idempotency-Key": "shared"},
        json={"request": "work"},
    ).json()
    with product_database(store) as connection:
        private = next(
            iter(connection.execute("SELECT * FROM cayu_product_operations"))
        )
    assert (
        client.get(
            f"/api/operations/{created['id']}",
            headers={"Authorization": "Bearer customer-b"},
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/operations/{private['session_id']}",
            headers={"Authorization": "Bearer customer-a"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/operations",
            headers={"Authorization": "Bearer customer-b", "Idempotency-Key": "shared"},
            json={"request": "work"},
        ).status_code
        == 409
    )


def test_idempotency_and_public_response_redaction(tmp_path) -> None:
    service, store, provider = assembled_service(tmp_path)
    client = TestClient(service.asgi_app)
    headers = {"Authorization": "Bearer customer-a", "Idempotency-Key": "same"}
    first = client.post("/api/operations", headers=headers, json={"request": "work"})
    second = client.post("/api/operations", headers=headers, json={"request": "work"})
    assert second.status_code == 200
    assert first.json() == second.json()
    assert len(provider.requests) == 1
    with product_database(store) as connection:
        private = next(
            iter(connection.execute("SELECT * FROM cayu_product_operations"))
        )
    receipt = json.loads(private["result_receipt"])
    assert receipt["publication_status"] == "completed"
    assert receipt["result"] == first.json()["result"]
    projected = repr(first.json())
    for field in ("tenant_id", "work_id", "session_id", "task_id", "idempotency_key"):
        assert private[field] not in projected
    conflict = client.post(
        "/api/operations", headers=headers, json={"request": "different"}
    )
    assert conflict.status_code == 409


def test_control_plane_separation_and_background_ownership_reload(tmp_path) -> None:
    producer_service, store, provider = assembled_service(tmp_path)

    async def reserve_work():
        return await store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key="background",
            request_fingerprint=product_request_fingerprint(
                "work", agent_name=producer_service.agent_name
            ),
            public_id="op_background",
            work_id="work_background",
            session_id="session_background",
            task_id="task_background",
            request_text="work",
        )

    reservation = asyncio.run(reserve_work())
    assert reservation.created

    # Simulate a separately constructed worker. Its queue input contains only
    # the opaque work id; tenant ownership and private Cayu ids come from the
    # reopened application-owned store.
    service, reloaded_store, _provider = assembled_service(tmp_path, provider=provider)
    completed = asyncio.run(service.execute_work("work_background"))

    assert completed is not None
    assert completed.status == "completed"
    assert completed.result == "allow-listed answer"
    assert len(provider.requests) == 1
    with product_database(reloaded_store) as connection:
        private = next(
            iter(connection.execute("SELECT * FROM cayu_product_operations"))
        )
    assert private["tenant_id"] == "tenant-a"
    assert private["public_id"] == "op_background"

    client = TestClient(service.asgi_app)
    assert client.get("/cayu/").status_code == 401
    assert (
        client.get("/cayu/", headers={"Authorization": "Bearer customer-a"}).status_code
        == 401
    )
    assert client.get("/cayu/", auth=("operator", "operator-secret")).status_code == 200
    assert client.get("/cayu/assets/missing.js").status_code == 401
    assert client.delete("/cayu/api/sessions/guessed-private-id").status_code == 401
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


@pytest.mark.parametrize("precreate_task", [False, True])
def test_replacement_worker_recovers_reservation_and_precreated_task(
    tmp_path,
    precreate_task,
) -> None:
    async def scenario() -> None:
        runtime_path = str(tmp_path / f"initial-runtime-{precreate_task}.db")
        product_path = str(tmp_path / f"initial-product-{precreate_task}.db")
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("allow-listed answer"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        first_store = SQLiteProductOperationStore(product_path)
        first_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=first_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        reservation = await first_store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key=f"initial-redelivery-{precreate_task}",
            request_fingerprint=product_request_fingerprint(
                "recover work", agent_name=first_service.agent_name
            ),
            public_id=f"op_initial_{precreate_task}",
            work_id=f"work_initial_{precreate_task}",
            session_id=f"session_initial_{precreate_task}",
            task_id=f"task_initial_{precreate_task}",
            request_text="recover work",
        )
        if precreate_task:
            await first_service.cayu_app.create_task(
                product_task_create(
                    reservation.operation,
                    agent_name=first_service.agent_name,
                )
            )

        replacement_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=SQLiteProductOperationStore(product_path),
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        completed = await replacement_service.execute_work(
            reservation.operation.work_id
        )

        assert completed is not None
        assert completed.status == "completed"
        assert completed.result == "allow-listed answer"
        assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_replacement_worker_settles_terminal_receipt_without_redispatch(
    tmp_path,
) -> None:
    class FailingSettlementStore(SQLiteProductOperationStore):
        async def finish(self, **_kwargs):
            raise RuntimeError("product settlement unavailable")

    async def scenario() -> None:
        runtime_path = str(tmp_path / "replacement-runtime.db")
        product_path = str(tmp_path / "replacement-product.db")
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("allow-listed answer"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        first_store = FailingSettlementStore(product_path)
        first_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=first_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        reservation = await first_store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key="replacement-terminal",
            request_fingerprint=product_request_fingerprint(
                "work", agent_name=first_service.agent_name
            ),
            public_id="op_replacement_terminal",
            work_id="work_replacement_terminal",
            session_id="session_replacement_terminal",
            task_id="task_replacement_terminal",
            request_text="work",
        )

        with pytest.raises(RuntimeError, match="product settlement unavailable"):
            await first_service.execute_work(reservation.operation.work_id)
        with product_database(first_store) as connection:
            row = connection.execute(
                "SELECT status, result_receipt FROM cayu_product_operations WHERE work_id = ?",
                (reservation.operation.work_id,),
            ).fetchone()
            assert row["status"] == "pending"
            assert json.loads(row["result_receipt"])["result"] == "allow-listed answer"
            connection.execute(
                "UPDATE cayu_product_operations SET execution_claim_expires_at = 0 WHERE work_id = ?",
                (reservation.operation.work_id,),
            )

        replacement_store = SQLiteProductOperationStore(product_path)
        replacement_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=replacement_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        completed = await replacement_service.execute_work(
            reservation.operation.work_id
        )

        assert completed is not None
        assert completed.status == "completed"
        assert completed.result == "allow-listed answer"
        assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_durable_receipt_and_settlement_acknowledgements_are_reconstructed(
    tmp_path,
) -> None:
    class CommitThenRaiseStore(SQLiteProductOperationStore):
        receipt_calls = 0
        finish_calls = 0

        async def record_result_receipt(self, **kwargs):
            receipt = await super().record_result_receipt(**kwargs)
            self.receipt_calls += 1
            if self.receipt_calls == 1:
                raise RuntimeError("receipt acknowledgement lost")
            return receipt

        async def finish(self, **kwargs):
            operation = await super().finish(**kwargs)
            self.finish_calls += 1
            if self.finish_calls == 1:
                raise RuntimeError("settlement acknowledgement lost")
            return operation

    async def scenario() -> None:
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("allow-listed answer"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        store = CommitThenRaiseStore(str(tmp_path / "acknowledgements-product.db"))
        service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(
                str(tmp_path / "acknowledgements-runtime.db")
            ),
            task_store=SQLiteTaskStore(str(tmp_path / "acknowledgements-runtime.db")),
            product_store=store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        reservation = await store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key="acknowledgement-reconstruction",
            request_fingerprint=product_request_fingerprint(
                "work", agent_name=service.agent_name
            ),
            public_id="op_acknowledgement_reconstruction",
            work_id="work_acknowledgement_reconstruction",
            session_id="session_acknowledgement_reconstruction",
            task_id="task_acknowledgement_reconstruction",
            request_text="work",
        )

        completed = await service.execute_work(reservation.operation.work_id)

        assert completed is not None
        assert completed.status == "completed"
        assert completed.result == "allow-listed answer"
        assert store.receipt_calls == 2
        assert store.finish_calls == 2
        assert len(provider.requests) == 1
        with product_database(store) as connection:
            row = connection.execute(
                "SELECT status, result, result_receipt FROM cayu_product_operations WHERE work_id = ?",
                (reservation.operation.work_id,),
            ).fetchone()
        assert row["status"] == "completed"
        assert row["result"] == "allow-listed answer"
        assert json.loads(row["result_receipt"])["result"] == "allow-listed answer"

    asyncio.run(scenario())


def test_concurrent_durable_replacement_workers_dispatch_once(tmp_path) -> None:
    class BlockingTaskStore(SQLiteTaskStore):
        verified_work_mutations_are_cancellation_quiescent = True

        def __init__(self, path):
            super().__init__(path)
            self.create_started = asyncio.Event()
            self.allow_create = asyncio.Event()

        async def create_task(self, request):
            self.create_started.set()
            await self.allow_create.wait()
            return await super().create_task(request)

    async def scenario() -> None:
        runtime_path = str(tmp_path / "concurrent-runtime.db")
        product_path = str(tmp_path / "concurrent-product.db")
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("single execution"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        first_task_store = BlockingTaskStore(runtime_path)
        first_store = SQLiteProductOperationStore(product_path)
        first_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=first_task_store,
            product_store=first_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        replacement_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=SQLiteProductOperationStore(product_path),
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        reservation = await first_store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key="concurrent-replacement",
            request_fingerprint=product_request_fingerprint(
                "work", agent_name=first_service.agent_name
            ),
            public_id="op_concurrent_replacement",
            work_id="work_concurrent_replacement",
            session_id="session_concurrent_replacement",
            task_id="task_concurrent_replacement",
            request_text="work",
        )

        first_execution = asyncio.create_task(
            first_service.execute_work(reservation.operation.work_id)
        )
        await first_task_store.create_started.wait()
        duplicate = await replacement_service.execute_work(
            reservation.operation.work_id
        )

        assert duplicate is not None and duplicate.status == "pending"
        assert provider.requests == []
        first_task_store.allow_create.set()
        completed = await first_execution
        assert completed is not None and completed.status == "completed"
        assert completed.result == "single execution"
        assert len(provider.requests) == 1

    asyncio.run(scenario())


def test_replacement_worker_continues_same_durable_session(tmp_path) -> None:
    async def scenario() -> None:
        runtime_path = str(tmp_path / "continuation-runtime.db")
        product_path = str(tmp_path / "continuation-product.db")
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("continued answer"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        )
        first_store = SQLiteProductOperationStore(product_path)
        first_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=first_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        reservation = await first_store.reserve(
            tenant_id="tenant-a",
            subject_id="test-subject",
            idempotency_key="replacement-continuation",
            request_fingerprint=product_request_fingerprint(
                "recover work", agent_name=first_service.agent_name
            ),
            public_id="op_replacement_continuation",
            work_id="work_replacement_continuation",
            session_id="session_replacement_continuation",
            task_id="task_replacement_continuation",
            request_text="recover work",
        )
        original_message = Message.text("user", reservation.operation.request_text)
        product_task = await first_service.cayu_app.task_store.create_task(
            product_task_create(
                reservation.operation,
                agent_name=first_service.agent_name,
            )
        )
        invocation_loop_policies = await first_service._continuation_loop_policies(
            reservation.operation.session_id
        )
        session_identity = profiled_session_identity(
            first_service.cayu_app,
            agent_name=first_service.agent_name,
            provider_name=provider.name,
            model="scripted-model",
            task_id=product_task.id,
            invocation_loop_policies=invocation_loop_policies,
        )
        tool_capability_ceiling = ToolCapabilityCeiling(
            tool_names=tuple(
                first_service.cayu_app._agents[first_service.agent_name].tools
            )
        )
        created_session = await first_service.cayu_app.session_store.create(
            run_request_with_task_invocation(
                RunRequest(
                    agent_name=first_service.agent_name,
                    session_id=reservation.operation.session_id,
                    task_id=reservation.operation.task_id,
                    messages=[original_message],
                    tool_capability_ceiling=tool_capability_ceiling,
                ),
                TaskInvocationSnapshot(
                    id=product_task.id,
                    session_id=product_task.session_id,
                    invocation=product_task.invocation,
                ),
            ),
            identity=session_identity,
            checkpoint_transform=lambda _session, checkpoint: (
                {
                    CHECKPOINT_SCHEMA_VERSION_KEY: CURRENT_CHECKPOINT_SCHEMA_VERSION,
                }
                if checkpoint is None
                else checkpoint
            ),
        )
        await first_service.cayu_app.task_store.start_task(
            reservation.operation.task_id,
            session_id=created_session.id,
            session_invocation=SessionInvocationBinding(
                id=created_session.id,
                session_instance_id=created_session.instance_id,
                invocation=created_session.invocation,
            ),
        )
        execution_profile = session_identity.execution_profile
        assert execution_profile is not None
        runtime_session_store = runtime_checkpoint_session_store(
            first_service.cayu_app.session_store
        )
        created_checkpoint = await runtime_session_store.load_checkpoint(
            created_session.id
        )
        interaction_id = "interaction_replacement_continuation"
        interaction_started_at = datetime.now(UTC)
        interaction_started_event_id = "interaction_start_replacement_continuation"
        interaction_started_event = Event(
            id=interaction_started_event_id,
            type=EventType.INTERACTION_STARTED,
            session_id=reservation.operation.session_id,
            interaction_id=interaction_id,
            timestamp=interaction_started_at,
            agent_name=first_service.agent_name,
            payload=InteractionSummaryEvidence(
                status=InteractionStatus.ACTIVE,
                start_event_id=interaction_started_event_id,
                started_at=interaction_started_at,
            ).model_dump(mode="json"),
        )
        await runtime_session_store.apply_invocation_lifecycle_command(
            AdmitInvocationCommand(
                session_id=reservation.operation.session_id,
                expected_session_instance_id=created_session.instance_id,
                expected_statuses=(SessionStatus.PENDING,),
                expected_run_epoch=created_session.run_epoch,
                expected_checkpoint_sha256=invocation_checkpoint_state_sha256(
                    created_checkpoint
                ),
                target_active_profile=ActiveInvocationExecutionProfile(
                    session_id=reservation.operation.session_id,
                    interaction_id=interaction_id,
                    run_epoch=created_session.run_epoch + 1,
                    profile=execution_profile,
                ),
                tool_capability_ceiling=tool_capability_ceiling,
                interaction_started_event=interaction_started_event,
                interaction_source_messages=(original_message,),
                defer_interaction_source=True,
                allow_pending_initial_interaction=True,
            ),
        )

        replacement_store = SQLiteProductOperationStore(product_path)
        replacement_service = build_service(
            mode=ServiceMode.PRODUCTION,
            provider=provider,
            session_store=SQLiteSessionStore(runtime_path),
            task_store=SQLiteTaskStore(runtime_path),
            product_store=replacement_store,
            product_access=AuthenticatedProductAccess(dependency=customer_auth),
            operator_access=AuthenticatedAccess(
                dependency=BasicAuth(username="operator", password="operator-secret")
            ),
        )
        completed = await replacement_service.execute_work(
            reservation.operation.work_id
        )

        assert completed is not None
        assert completed.status == "completed"
        assert completed.result == "continued answer"
        assert len(provider.requests) == 1
        assert [
            part.text
            for message in provider.requests[0].messages
            for part in message.content
        ] == [
            "recover work",
            "Continue this interrupted operation from its durable session state. "
            "Do not repeat work whose outcome is already recorded.",
        ]
        task = await replacement_service.cayu_app.task_store.load_task(
            reservation.operation.task_id
        )
        assert task is not None and task.status is TaskStatus.COMPLETED
        state = await replacement_service.cayu_app.session_store.load_state(
            reservation.operation.session_id
        )
        assert state is not None and state.status is SessionStatus.COMPLETED

    asyncio.run(scenario())


def test_workload_secret_is_rejected_before_generated_store_write(tmp_path) -> None:
    secret = "workload-secret-value"
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("unused"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    )
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        secret_redactor=SecretRedactor(secret),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name="__AGENT_NAME__",
            model="scripted-model",
        )
    )
    store = SQLiteProductOperationStore(str(tmp_path / "secret-boundary.db"))
    service = create_agent_service(
        app,
        agent_name="__AGENT_NAME__",
        mode=ServiceMode.PRODUCTION,
        product_access=AuthenticatedProductAccess(dependency=customer_auth),
        operator_access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="operator-secret")
        ),
        product_store=store,
    )

    response = TestClient(service.asgi_app).post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-a",
            "Idempotency-Key": "secret-boundary",
        },
        json={"request": f"use {secret}"},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid product request."}
    assert provider.requests == []
    with product_database(store) as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM cayu_product_operations"
            ).fetchone()[0]
            == 0
        )


def test_split_model_secret_is_redacted_before_generated_store_write(tmp_path) -> None:
    secret = "workload-secret-value"
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.text_delta("workload-"),
            ModelStreamEvent.text_delta("secret-value"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    )
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        secret_redactor=SecretRedactor(secret),
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name="__AGENT_NAME__",
            model="scripted-model",
        )
    )
    store = SQLiteProductOperationStore(str(tmp_path / "result-secret-boundary.db"))
    service = create_agent_service(
        app,
        agent_name="__AGENT_NAME__",
        mode=ServiceMode.PRODUCTION,
        product_access=AuthenticatedProductAccess(dependency=customer_auth),
        operator_access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="operator-secret")
        ),
        product_store=store,
    )

    response = TestClient(service.asgi_app).post(
        "/api/operations",
        headers={
            "Authorization": "Bearer customer-a",
            "Idempotency-Key": "result-secret-boundary",
        },
        json={"request": "safe work"},
    )

    assert response.status_code == 201
    assert response.json()["result"] == "[REDACTED_SECRET]"
    with product_database(store) as connection:
        row = connection.execute(
            "SELECT result, result_receipt FROM cayu_product_operations"
        ).fetchone()
    result = row["result"]
    receipt = row["result_receipt"]
    assert result == "[REDACTED_SECRET]"
    assert secret not in result
    assert secret not in receipt
    assert json.loads(receipt)["result"] == "[REDACTED_SECRET]"


def test_provider_error_and_prompt_sentinels_are_redacted(tmp_path) -> None:
    provider = ScriptedModelProvider(
        [
            ModelStreamEvent.error("provider-error-sentinel"),
            ModelStreamEvent.completed({"finish_reason": "error"}),
        ]
    )
    service, _store, _provider = assembled_service(tmp_path, provider=provider)
    response = TestClient(service.asgi_app).post(
        "/api/operations",
        headers={"Authorization": "Bearer customer-a", "Idempotency-Key": "failure"},
        json={"request": "private-prompt-sentinel"},
    )
    assert response.status_code == 201
    assert response.json()["status"] == "failed"
    assert response.json()["result"] is None
    assert "provider-error-sentinel" not in response.text
    assert "private-prompt-sentinel" not in response.text
"""

_SERVICE_GUIDANCE = """

## Public service security contract

This project uses Cayu's maintained public-service factory. Product customers
authenticate at `/api/operations`; `/cayu/` is the separate Developer
dashboard. Every product read is tenant-qualified through the product operation
store, which `build_service()` opens with the other stores in
`configuration/storage.py`. Never authorize from request tenant fields, Cayu
IDs, labels, metadata, model output, or tool input, and never return raw runtime
records to customers.

`build_service()` hands the stores it opens to the app through
`build_app(owned_resources=...)`, so they close when the service shuts down.
If `build_app()` or `create_agent_service()` raises first, `close_on_failure()`
closes them before the error propagates. Stores you inject into
`build_service()` or `build_app()` stay yours to close.

The product operation store is Cayu's `SQLiteProductOperationStore` locally and
`PostgresProductOperationStore` when `CAYU_DATABASE_URL` selects PostgreSQL. Its
records live in the `cayu_product_operations` table of the configured database,
so `cayu storage migrate` creates them, and several service processes can share
one PostgreSQL database. Its execution claim, heartbeat, and terminal write are
one durability contract; a replacement store must keep their atomic, same-claim
replay behavior. The worker must match the reservation's canonical agent/request
fingerprint before it creates Cayu work. Recheck the claim immediately before
provider execution, and retain the settling claim identity on terminal rows so
late heartbeats and acknowledgement reconstruction cannot confuse a successful
settlement with ownership loss. A queue or worker redelivery must not execute
live owned work while another claim remains valid or overwrite an existing
terminal result.
Before Cayu commits session completion, the maintained executor records a
content-bound publication receipt for the exact final conversational model
event and bounded result (or an explicit unsafe-result publication failure).
The same receipt reconstructs acknowledgement loss; only the current execution
claim may advance it to a later durable event sequence. A replacement worker can
therefore settle terminal completed or failed Cayu work from bounded evidence
without redispatching provider work or scraping a transcript. Live, interrupted,
contradictory, unsupported, or evidence-bounded work remains pending and releases
its exact execution claim. Recoverable abandoned work is fenced through Cayu's
durable incomplete-session recovery and resumed on the same session and task;
the allow-listed `recovery_status` reports active, approval, input, interrupted,
or manual-reconciliation states without exposing raw runtime records.
The maintained Developer dashboard mount attaches this publication contract to
dashboard resume, approval, user-input, and tool-recovery continuations. It uses
the private application-owned session index, acquires and heartbeats the product
claim only at final publication, and interrupts instead of completing without a
receipt when another product worker owns that claim. These process-local loop
policies never cross the HTTP body or durable runtime record boundary.
Release is idempotent after acknowledgement loss and cannot clear a successor's
claim.
This lease does not provide exactly-once provider effects if a process stalls
beyond its lease or dies after external work begins; applications that require
that guarantee need an idempotent external-effect and worker-recovery design.

The create endpoint accepts at most 1 MiB of encoded JSON, rejects duplicate
object keys, rejects caller-controlled tenant, idempotency, or request values
that collide with the application's workload-secret registry before reservation,
and marks product responses `private, no-store`. It never persists a redacted
request because doing so would change delayed execution semantics. The maintained
executor redacts across model-delta boundaries before retaining only the bounded
final model turn, not the complete runtime event stream. Every public projection
redacts stored results again with the current workload-secret registry. A secret
collision in a public identifier fails closed. Keep equivalent bounds,
redaction, and cache controls when extending the product API.

Local development is explicit and loopback-only:

```bash
uv run --no-sync cayu serve --dev
```

In another terminal, exercise the customer route with explicit development
identity headers (these headers are rejected as an identity source in the
production profile):

```bash
curl -X POST http://127.0.0.1:8000/api/operations \\
  -H 'Content-Type: application/json' \\
  -H 'Idempotency-Key: local-request-1' \\
  -H 'X-Cayu-Dev-Tenant: local-tenant' \\
  -H 'X-Cayu-Dev-Subject: local-user' \\
  -d '{"request":"YOUR REQUEST"}'
```

For production, configure `PRODUCT_AUTH_TOKENS_JSON` and
`CAYU_OPERATOR_BEARER_TOKEN`, run without `--dev`, and require both:

```bash
export PRODUCT_AUTH_TOKENS_JSON='{"replace-customer-token":{"tenant_id":"tenant-a","subject_id":"user-a"}}'
export CAYU_OPERATOR_BEARER_TOKEN='replace-operator-token'
uv run --no-sync cayu serve --host 0.0.0.0
```

The `cayu serve` listener uses plain HTTP. Put it behind a trusted
TLS-terminating ingress or reverse proxy, restrict the backend listener to that
trusted network, and expose only the HTTPS endpoint to customers and dashboard users.
Never send either bearer token over a directly exposed HTTP connection.

The generated token map is a bounded self-hosted example, not an identity
provider. Replace its authentication dependency with your trusted application
authority while continuing to return server-derived `ProductPrincipal` values.

```bash
uv run --no-sync cayu check --deploy --fail-on warning --json
uv run --no-sync pytest -q tests/test_public_service_security.py
```

The check verifies the maintained factory, configured exposure posture, and
authenticated Developer dashboard. The assembled-ASGI tests prove the generated
customer authorization behavior. Routes added outside this factory, including
an arbitrary ASGI or Uvicorn target, remain unverified by Cayu.

The unauthenticated `/health` exception returns only `{"ok": true}`. Do not add
product, tenant, session, task, provider, or runtime evidence to health or
readiness responses.
"""

_SERVICE_AGENTS_GUIDANCE = """

## Public-service invariant

This is the supported multi-user service template. Preserve `build_service()`
as the one serving/check/test factory. Product customer identity comes only
from `AuthenticatedProductAccess`; authorize every resource through a
tenant-qualified lookup in the application-owned product store. Keep the
Developer dashboard policy separate and never expose `/cayu/` or raw Cayu evidence to
customers. An arbitrary ASGI route is outside Cayu's verification boundary.

Before declaring production work complete, run these with
`PRODUCT_AUTH_TOKENS_JSON` and `CAYU_OPERATOR_BEARER_TOKEN` set (throwaway
values are fine locally, as in the CI workflow):

- `uv run --no-sync cayu check --deploy --fail-on warning --json`
- `uv run --no-sync pytest -q tests/test_public_service_security.py`

Without them, the deploy check reports the product API and the Developer
dashboard as unauthenticated and names the settings to provide. The everyday
`uv run --no-sync cayu check --fail-on warning --json` needs neither.
"""

_GITIGNORE = (
    ".cayu/\ndata/\n__pycache__/\n*.pyc\n.pytest_cache/\n.venv/\n.env\n.env.*\n!.env.example\n"
)

# pytest loads the root conftest.py before it imports any test module.
_ROOT_CONFTEST_PY = '''"""Stop early when pytest runs without Cayu installed.

When the project's own pytest is missing from .venv, a pytest from elsewhere on
PATH can run instead, and every test then fails with "No module named 'cayu'".
__MEMORY_KEY_DOC__"""

import importlib.util
__MEMORY_KEY_IMPORTS__import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent / "tests"


def pytest_plugin_registered(plugin: object) -> None:
    # pytest calls this as soon as it registers this file, once for each plugin
    # registered so far, which includes its configuration. That is before it
    # imports tests/conftest.py, which can import cayu itself.
    if not isinstance(plugin, pytest.Config) or importlib.util.find_spec("cayu"):
        return
    namespace = getattr(plugin, "known_args_namespace", None)
    arguments = getattr(namespace, "file_or_dir", None) or ["."]
    for argument in arguments:
        path = (plugin.invocation_params.dir / argument.split("::")[0]).resolve()
        # Only runs that collect this project's tests. A nested project with its
        # own environment, such as a coding target, is left alone.
        if path.is_relative_to(_TESTS) or _TESTS.is_relative_to(path):
            raise pytest.UsageError(
                f"Cayu isn't installed for {sys.executable}, the Python running "
                "pytest, so this pytest probably comes from outside the project. "
                "Run `uv sync` to install the project's test tools (its `dev` "
                "dependency group), then `uv run --no-sync pytest`."
            )
__MEMORY_KEY_HOOK__'''

_ROOT_CONFTEST_MEMORY_KEY_DOC = """
With automatic memory, building the app needs a memory evidence key. A fresh
checkout, such as a CI job, has neither CAYU_MEMORY_EVIDENCE_KEY nor the
git-ignored data/memory-evidence.key, so the tests get a throwaway key for this
pytest run. Nothing deployed runs this file: a deployment still needs its own key.
"""

# A hook rather than module code: importing a conftest has no side effects.
_ROOT_CONFTEST_MEMORY_KEY_HOOK = """

def pytest_configure(config: pytest.Config) -> None:
    # configuration/settings.py reads CAYU_MEMORY_EVIDENCE_KEY first, then this file.
    local_key = Path(__file__).resolve().parent / "data" / "memory-evidence.key"
    if "CAYU_MEMORY_EVIDENCE_KEY" in os.environ or local_key.is_file():
        return
    environment = pytest.MonkeyPatch()
    environment.setenv("CAYU_MEMORY_EVIDENCE_KEY", secrets.token_urlsafe(48))
    config.add_cleanup(environment.undo)
"""


def _root_conftest(plan: ApplicationPlan) -> str:
    """The root conftest.py; with memory it also lends the tests a throwaway key."""

    memory = "memory" in plan.capabilities
    parts = {
        "__MEMORY_KEY_DOC__": _ROOT_CONFTEST_MEMORY_KEY_DOC if memory else "",
        "__MEMORY_KEY_IMPORTS__": "import os\nimport secrets\n" if memory else "",
        "__MEMORY_KEY_HOOK__": _ROOT_CONFTEST_MEMORY_KEY_HOOK if memory else "",
    }
    source = _ROOT_CONFTEST_PY
    for token, text in parts.items():
        source = source.replace(token, text)
    return source


def add_new_parser(subparsers: argparse._SubParsersAction) -> None:
    from cayu.cli.scaffold_ci import CI_WORKFLOW_PATH

    parser = subparsers.add_parser(
        "new",
        help="Scaffold a new Cayu agent project.",
        description=(
            "Scaffold a new Cayu application project. Follow the printed `uv sync` "
            "and credential-free verification commands next."
        ),
    )
    parser.add_argument(
        "name",
        nargs="?",
        help="Project name (also the directory name); required unless using discovery.",
    )
    parser.add_argument(
        "--agent-name",
        help="Registered first-agent name (default: project name).",
    )
    parser.add_argument(
        "--dir",
        metavar="DIR",
        default=".",
        help="Parent directory to create the project in (default: current directory).",
    )
    parser.add_argument(
        "--provider",
        choices=(
            "neutral",
            "openai",
            "anthropic",
            "openrouter",
            "cayu-gateway",
            "openai-subscription",
        ),
        help=(
            "Provider adapter (default: neutral). Omit for a provider-neutral scaffold; "
            "CAYU_PROVIDER can select or override it later."
        ),
    )
    parser.add_argument(
        "--preset",
        choices=tuple(spec.name for spec in PRESETS),
        help=(
            "Application shape; choose it by the work. agent (default): an agent one person "
            "or team runs. coding: it edits a code repository and runs its tests. "
            "service: your own product or other systems call it over an "
            "authenticated API; API only. Every preset but service comes with a web app for "
            "your team; --without web-app leaves it out. b2b: the web app plus "
            "organizations; choose it (or --with organizations on agent) only when separate "
            "organizations (client firms, households) share one deployment, each with several "
            "people who sign in and see only their own organization's data, not for your own "
            "customers or users. See --list-presets."
        ),
    )
    # Deprecated: every project now selects its database at runtime through
    # CAYU_DATABASE_URL. Existing scripts and generated AGENTS.md commands may
    # still pass it, so both old values are accepted and ignored with a notice.
    parser.add_argument(
        "--database",
        choices=("sqlite", "postgres"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--execution",
        choices=tuple(spec.name for spec in ADAPTERS if spec.kind == "execution"),
        help="Execution adapter (default: none; docker is admitted only for coding).",
    )
    parser.add_argument(
        "--with",
        dest="with_capabilities",
        action="append",
        default=[],
        metavar="CAPABILITY",
        help="Enable a maintained optional capability; repeat or use comma-separated names.",
    )
    parser.add_argument(
        "--without",
        dest="without_capabilities",
        action="append",
        default=[],
        metavar="CAPABILITY",
        help=(
            "Turn off a default preset capability, such as web-app, and leave out the files "
            "only it uses; --dry-run groups the files by the flag that removes them."
        ),
    )
    parser.add_argument(
        "--ci",
        choices=CI_CHOICES,
        help=(
            "CI workflow to write (default: github, a GitHub Actions workflow at "
            f"{CI_WORKFLOW_PATH} that runs the tests and `cayu check` without secrets). "
            "none writes no workflow."
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for omitted choices when attached to a terminal.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and validate the exact generation plan without writing files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit stable structured discovery, plan, error, or creation output.",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List package-shipped maintained presets without creating a project.",
    )
    parser.add_argument(
        "--list-capabilities",
        action="store_true",
        help="List selectable, preset-owned, and extension-only capability seams.",
    )
    parser.add_argument(
        "--explain",
        metavar="CAPABILITY",
        help="Explain one package-shipped capability without creating a project.",
    )
    parser.add_argument(
        "--coding-toolchain",
        choices=("python",),
        help=(
            "Explicit admitted profile for Docker coding execution. The generated "
            "Python profile is the first built-in; applications may register custom "
            "DockerCodingToolchainProfile values in environments/coding.py."
        ),
    )
    parser.add_argument(
        "--coding-command-authority",
        choices=("structured",),
        help=(
            "Model-facing command authority for Docker coding. The maintained "
            "surface accepts only application-owned structured selectors."
        ),
    )


def _installed_cayu_version() -> str:
    return package_version()


@dataclass(frozen=True)
class _CayuSourceCheckout:
    root: Path
    version: str


def _cayu_source_checkout(package_dir: Path | None = None) -> _CayuSourceCheckout | None:
    """Return the source checkout this Cayu runs from, or None for a release install.

    An editable or ``PYTHONPATH`` install runs a checkout's code, and its installed
    metadata can be stale. A ``cayu==<version>`` pin would then install a PyPI
    release with different code, so projects point at the checkout instead. A
    release install lives under site-packages and keeps the PyPI pin.
    """

    package = (
        Path(__file__).resolve().parents[1] if package_dir is None else package_dir
    ).resolve()
    if any(part in {"site-packages", "dist-packages"} for part in package.parts):
        return None
    # Flat (``cayu/``) or src (``src/cayu/``) layout.
    for root in (package.parent, package.parent.parent):
        try:
            document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, tomllib.TOMLDecodeError):
            continue
        project = document.get("project")
        if (
            isinstance(project, dict)
            and project.get("name") == "cayu"
            and isinstance(project.get("version"), str)
        ):
            return _CayuSourceCheckout(root=root, version=project["version"])
    return None


def _uses_cayu_source_checkout(plan: ApplicationPlan) -> bool:
    # The coding Docker image runs `uv sync --frozen` without the host checkout;
    # it installs unreleased Cayu through the reviewed `cayu_wheel` instead.
    return not (plan.preset == "coding" and plan.execution == "docker")


def project_files(
    name: str,
    *,
    agent_name: str | None = None,
    provider: str | None = None,
    coding_toolchain: str | None = None,
    coding_command_authority: str | None = None,
    preset: str | None = None,
    execution: str | None = None,
    with_capabilities: tuple[str, ...] = (),
    without_capabilities: tuple[str, ...] = (),
    application_plan: ApplicationPlan | None = None,
) -> dict[str, str]:
    """Render every project file, keeping only the selected capability branches."""

    from cayu.cli._constant_branches import ConstantBranchError, simplify_constant_branches

    if application_plan is None:
        application_plan = normalize_application_plan(
            name=name,
            agent_name=name if agent_name is None else agent_name,
            preset=preset or "agent",
            provider=provider or "neutral",
            execution=execution or "none",
            coding_toolchain=coding_toolchain,
            coding_command_authority=coding_command_authority,
            with_capabilities=with_capabilities,
            without_capabilities=without_capabilities,
        )
    files = _without_removed_capability_files(
        _rendered_project_files(
            name,
            coding_toolchain=coding_toolchain,
            coding_command_authority=coding_command_authority,
            application_plan=application_plan,
        ),
        application_plan,
    )
    simplified: dict[str, str] = {}
    for relative, content in files.items():
        if not relative.endswith(".py"):
            simplified[relative] = content
            continue
        try:
            simplified[relative] = wrap_long_constants(simplify_constant_branches(content))
        except ConstantBranchError as exc:
            raise ConstantBranchError(f"{relative}: {exc}") from exc
    return simplified


def _without_removed_capability_files(
    files: dict[str, str], plan: ApplicationPlan
) -> dict[str, str]:
    """Leave out the owned files of default capabilities the plan turned off."""

    removed = removed_capability_files(plan)
    kept_paths = [path for path in files if path not in removed]
    # A preset can put its own module in a capability's package, such as the
    # coding preset's knowledge/coding.py; that package keeps its __init__.py.
    packages = {path.rsplit("/", 1)[0] + "/" for path in kept_paths if "/" in path}
    return {
        path: content
        for path, content in files.items()
        if path not in removed
        or (path.endswith("/__init__.py") and path.removesuffix("__init__.py") in packages)
    }


def project_file_paths(plan: ApplicationPlan) -> frozenset[str]:
    """Return the paths ``project_files`` writes for a plan, skipping its branch simplification."""

    return frozenset(
        _without_removed_capability_files(
            _rendered_project_files(plan.name, application_plan=plan), plan
        )
    )


def _rendered_project_files(
    name: str,
    *,
    agent_name: str | None = None,
    provider: str | None = None,
    coding_toolchain: str | None = None,
    coding_command_authority: str | None = None,
    preset: str | None = None,
    execution: str | None = None,
    with_capabilities: tuple[str, ...] = (),
    without_capabilities: tuple[str, ...] = (),
    application_plan: ApplicationPlan | None = None,
) -> dict[str, str]:
    from cayu.cli.scaffold_ci import ci_files, ci_guidance
    from cayu.cli.scaffold_improvement import improvement_files

    if application_plan is None:
        application_plan = normalize_application_plan(
            name=name,
            agent_name=name if agent_name is None else agent_name,
            preset=preset or "agent",
            provider=provider or "neutral",
            execution=execution or "none",
            coding_toolchain=coding_toolchain,
            coding_command_authority=coding_command_authority,
            with_capabilities=with_capabilities,
            without_capabilities=without_capabilities,
        )
    files = _rendered_preset_files(
        name,
        coding_toolchain=coding_toolchain,
        coding_command_authority=coding_command_authority,
        application_plan=application_plan,
    )
    if "evals/agent.py" in files:
        # Compass judges proposed changes by these objectives; the floor names the
        # suite the preset's own eval defines.
        suite = re.search(r'EvalSuite\(\s*id="([^"]+)"', files["evals/agent.py"])
        if suite is None:
            raise ValueError("evals/agent.py defines no EvalSuite id for the objectives file.")
        files[_OBJECTIVES_PATH] = _OBJECTIVES_TOML.replace("__SUITE_ID__", suite.group(1))
        files.update(improvement_files(files, _IMPROVEMENT_TOML))
    # Last, so the workflow sees every file the preset added, such as a web app.
    guidance = ci_guidance(application_plan, files)
    for guidance_name in ("README.md", "AGENTS.md"):
        files[guidance_name] += guidance
    files.update(ci_files(application_plan, files))
    return files


def _rendered_preset_files(
    name: str,
    *,
    coding_toolchain: str | None,
    coding_command_authority: str | None,
    application_plan: ApplicationPlan,
) -> dict[str, str]:
    from cayu.cli.scaffold_app_database import APP_DATABASE, app_database_files
    from cayu.cli.scaffold_convention import (
        application_guidance,
        capability_card,
        convention_files,
        local_database_path,
        scaffold_contract,
    )
    from cayu.cli.scaffold_remembered_approvals import remembered_approvals_files
    from cayu.cli.scaffold_web_app import web_app_project_files

    plan = application_plan
    resolved_agent_name = plan.agent_name
    provider = plan.provider_alias
    if coding_toolchain is not None and coding_toolchain != plan.coding_toolchain:
        raise ValueError("coding_toolchain conflicts with the normalized plan.")
    if (
        coding_command_authority is not None
        and coding_command_authority != plan.coding_command_authority
    ):
        raise ValueError("coding_command_authority conflicts with the normalized plan.")
    reviewer_name = f"{resolved_agent_name}-reviewer"
    source_checkout = _cayu_source_checkout()
    # A checkout's own version, not its possibly stale installed metadata.
    version = _installed_cayu_version() if source_checkout is None else source_checkout.version
    source_path = (
        json.dumps(str(source_checkout.root), ensure_ascii=False).replace("\x7f", r"\u007f")
        if source_checkout is not None
        else ""
    )
    uv_sources = (
        f"\n[tool.uv.sources]\ncayu = {{ path = {source_path}, editable = true }}\n"
        if source_checkout is not None and _uses_cayu_source_checkout(plan)
        else ""
    )
    # Every project can switch to PostgreSQL through CAYU_DATABASE_URL.
    # Every preset is served with `cayu serve`, which needs the server extra at runtime.
    # The otel extra lets configuration/runtime.py export over OTLP when the
    # environment names a collector.
    runtime_extra = "[otel,postgres,server]"
    dev_dependencies = ["pytest"]
    ruff_settings = ""
    if plan.installs_ruff():
        dev_dependencies.append("ruff>=0.15.15,<0.16")
        # uv's cache is in .cayu/, and Ruff reads .gitignore only inside a Git repository.
        ruff_settings = '[tool.ruff]\nextend-exclude = [".cayu"]\n\n'

    def render(
        template: str,
        additional_replacements: dict[str, str] | None = None,
    ) -> str:
        provider_display = provider or "no live provider"
        provider_literal = "None" if provider is None else json.dumps(provider)
        knowledge_selected = "knowledge" in plan.capabilities
        database_readme_proof_guidance = (
            "Run setup and proof commands in the listed order. Do not parallelize "
            "commands that construct the application against the same database; "
            "first use of local SQLite may initialize or migrate its schema."
        )
        database_agents_proof_guidance = (
            "- Run setup and proof commands sequentially. Do not parallelize application-\n"
            "  constructing commands against the same database."
        )
        database_evals_storage_guidance = (
            "the configured durable Evals store (`CAYU_DATABASE_URL`, else "
            f"`{local_database_path(plan)}`)"
        )
        coding_database_summary = (
            "durable knowledge" if knowledge_selected else "no configured knowledge store or tools"
        )
        coding_state_storage = (
            "Artifact state is stored below that protected `.cayu` boundary; "
            + (
                "session, task, and knowledge state lives in the configured database "
                "(`CAYU_DATABASE_URL`, else `.cayu/runtime/cayu.db`). Use the registered "
                "Git, artifact, and knowledge tools at their authenticated boundaries instead."
                if knowledge_selected
                else "session and task state lives in the configured database "
                "(`CAYU_DATABASE_URL`, else `.cayu/runtime/cayu.db`). "
                "No knowledge store or knowledge tools are configured."
            )
        )
        if plan.preset == "coding" and not {"tasks", "artifacts"} <= set(plan.capabilities):
            states = ["session"] + [
                item for item in ("tasks", "knowledge") if item in plan.capabilities
            ]
            coding_state_storage = (
                ", ".join(states).capitalize()
                + " state uses the configured database (`CAYU_DATABASE_URL`, else the "
                + "protected `.cayu/runtime/cayu.db`). "
                + (
                    "Artifacts use protected `.cayu` storage. "
                    if "artifacts" in plan.capabilities
                    else "Artifacts are not configured. "
                )
                + (
                    "No knowledge store or knowledge tools are configured."
                    if not knowledge_selected
                    else "Use knowledge tools through their scoped boundary."
                )
            )
        replacements = {
            "__PROJECT_NAME__": name,
            "__PRESET_OVERVIEW__": (
                "A maintained two-agent coding composition for a trusted Git repository. Its primary\nagent and bounded reviewer use generated repository tools, policy, knowledge,\ndelegation, and human-input seams that are part of this preset rather than optional\nadditions to a model-only starter."
                if plan.preset == "coding"
                and {"delegation", "knowledge", "human-input"} <= set(plan.capabilities)
                else "A maintained coding composition for a trusted Git repository. Its explicit\nconstructors expose only the capabilities selected in the scaffold profile."
                if plan.preset == "coding"
                else "An agent that several businesses share. Organizations and memberships live in the\napplication's own tables (`domain/organizations.py`), and `policies/access.py` turns\neach person's current membership into Cayu resource-access grants, so everyone sees\nonly their own conversations and their organization's. Its registered specialist\nidentity is `__AGENT_NAME__`.".replace(
                    "__AGENT_NAME__", resolved_agent_name
                )
                if ORGANIZATIONS in plan.capabilities
                else "A Cayu application with the standard capability layout. Its registered specialist\nidentity is `__AGENT_NAME__`. The scaffold profile records its selected capabilities.".replace(
                    "__AGENT_NAME__", resolved_agent_name
                )
            ),
            "__AGENT_OWNERSHIP__": (
                "This preset registers a primary coding agent and a bounded reviewer. Extend the\nprimary through the canonical generated regions in `agents/agent.py` and\n`agents/registration.py`. Keep the reviewer tool-free unless a reviewed composition\nchange intentionally expands its role.\nDo not create echo, pass-through, or placeholder tools."
                if plan.preset == "coding" and "delegation" in plan.capabilities
                else "The registered specialist identity is `__AGENT_NAME__`.\n\nEdit the existing agent, test, and eval to implement the user's first requested\njob. Do not retain the starter and add a second agent. Tools are registered in\n`agents/registration.py`; change their policies deliberately. Do not create echo,\npass-through, or placeholder tools.".replace(
                    "__AGENT_NAME__", resolved_agent_name
                )
            ),
            # The coding primary's constrained policy refuses `generate tool --effect external`.
            "__CODING_CONVERSION_ROW__": (
                ""
                if plan.preset == "coding"
                else "| Editing files and running tests in a code repository | "
                "`uv run --no-sync cayu generate preset coding --execution docker` converts "
                "this project to the coding preset; review `--dry-run --table` first. It "
                "never overwrites files you changed. | `cayu guide applications#planning` |\n"
            ),
            "__EXTERNAL_APPROVAL_GENERATOR__": (
                "A specialist generated with `cayu generate slice NAME --tool TOOL --effect "
                "external`, which gets its own approval boundary; use snake_case names, such "
                "as `issue_filer`"
                if plan.preset == "coding"
                else "A tool generated with `cayu generate tool NAME --agent "
                + resolved_agent_name
                + " --effect external`"
            ),
            "__AGENT_NAME__": resolved_agent_name,
            "__REVIEWER_NAME__": reviewer_name,
            "__CAYU_VERSION__": version,
            "__RUNTIME_DEPENDENCIES__": json.dumps(
                [
                    f"cayu{runtime_extra}=={version}",
                    *capability_dependencies(plan),
                ]
            ),
            "__DEV_DEPENDENCIES__": json.dumps(dev_dependencies),
            "__RUFF_SETTINGS__": ruff_settings,
            "__UV_SOURCES__": uv_sources,
            "__SERVICE_FACTORY__": (
                'service_factory = "service:build_service"\n' if plan.preset == "service" else ""
            ),
            # A public service owns its product and operator access policies; every
            # other preset protects `cayu serve` with environment operator credentials.
            "__SERVE_AUTH__": "" if plan.preset == "service" else _SERVE_AUTH,
            "__MODEL_SELECTION_README__": (
                "The `primary` slot in `agents/registration.py` uses the configured model by default.\n"
                "Set `CAYU_MODEL` to override that default. To choose an approved model for new\n"
                "sessions in Cayu Cloud, run\n"
                "`cayu cloud gateway models use MODEL --application AGENT`.\n"
                "The chosen model takes precedence over the default."
                + (
                    "\nThe reviewer uses the slot too, unless `REVIEWER_MODEL` in\n"
                    "`agents/reviewer.py` names a model of its own."
                    if plan.preset == "coding" and "delegation" in plan.capabilities
                    else ""
                )
            ),
            "__SERVE_DEPLOYMENT_README__": (
                "" if plan.preset == "service" else _SERVE_DEPLOYMENT_README
            ),
            "__SERVE_DEPLOYMENT_AGENTS__": (
                "" if plan.preset == "service" else _SERVE_DEPLOYMENT_AGENTS
            ),
            "__EVAL_TARGET__": (
                'eval_target = "evals.agent:build_eval"\n\n' + _IMPROVEMENT_TOML
                if "evals" in plan.capabilities
                else ""
            ),
            # Local tooling default; CAYU_DATABASE_URL overrides it for the CLI and app.
            "__SESSION_STORE__": f'backend = "sqlite"\npath = "{local_database_path(plan)}"',
            "__PROVIDER_DISPLAY__": provider_display,
            "__PROVIDER_LITERAL__": provider_literal,
            "__PROVIDER_GUIDE_POINTER__": _PROVIDER_GUIDE_POINTER,
            "__DATABASE_README_PROOF_GUIDANCE__": database_readme_proof_guidance,
            "__DATABASE_AGENTS_PROOF_GUIDANCE__": database_agents_proof_guidance,
            "__DATABASE_EVALS_STORAGE_GUIDANCE__": database_evals_storage_guidance,
            "__CODING_DATABASE_SUMMARY__": coding_database_summary,
            "__CODING_STATE_STORAGE__": coding_state_storage,
        }
        if additional_replacements is not None:
            replacements.update(additional_replacements)
        token_re = re.compile(
            "|".join(re.escape(token) for token in sorted(replacements, key=len, reverse=True))
        )
        return token_re.sub(
            lambda match: replacements[match.group(0)],
            template,
        )

    files = {
        "run.py": _RUN_PY,
        "conftest.py": _root_conftest(plan),
        "agents/__init__.py": "",
        "tests/test_agent.py": render(_TEST_PY),
        "evals/__init__.py": "",
        "evals/agent.py": render(_EVAL_PY),
        "pyproject.toml": render(_PYPROJECT),
        "README.md": render(_README),
        "AGENTS.md": render(_AGENTS_MD),
        ".gitignore": _GITIGNORE,
    }
    files.update(convention_files(plan, render=render))
    if "knowledge" in plan.capabilities:
        for relative in ("tests/test_agent.py", "evals/agent.py"):
            files[relative] = re.sub(
                r"^( +)task_store=InMemoryTaskStore\(\),\n",
                r"\1task_store=InMemoryTaskStore(),\n\1knowledge_store=InMemoryKnowledgeStore(),\n",
                files[relative].replace(
                    "from cayu.sessions import InMemorySessionStore\n",
                    "from cayu.sessions import InMemorySessionStore\n"
                    "from cayu.storage import InMemoryKnowledgeStore\n",
                ),
                flags=re.MULTILINE,
            )
    files["pyproject.toml"] += scaffold_contract(plan)
    if "tasks" not in plan.capabilities:
        for relative in ("tests/test_agent.py", "evals/agent.py"):
            files[relative] = (
                files[relative]
                .replace("task_store=InMemoryTaskStore(),", "task_store=None,")
                .replace("from cayu.tasks import InMemoryTaskStore\n", "")
            )
    files["README.md"] += application_guidance(plan)
    files["AGENTS.md"] += application_guidance(plan)
    if APP_DATABASE in plan.capabilities:
        files.update(
            app_database_files(
                postgres_only="organizations" in plan.capabilities,
                local_database=local_database_path(plan),
            )
        )
        # Only a project with the capability gets the card: it owns `database/`.
        files["database/CAPABILITY.md"] = capability_card(plan, APP_DATABASE)
    if "evals" not in plan.capabilities:
        files.pop("evals/agent.py", None)
        for guidance_name in ("README.md", "AGENTS.md"):
            files[guidance_name] = files[guidance_name].replace(
                "uv run --no-sync cayu eval run",
                "evals are not configured in this profile",
            )
    if plan.preset == "coding":
        from cayu.cli.coding_composition import coding_project_files

        files.update(
            coding_project_files(
                files=files,
                render=render,
                plan=plan,
            )
        )
        files.update(web_app_project_files(files=files, plan=plan))
        return files
    if plan.preset in ("agent", "b2b"):
        # The web app's people are the Agent's operators, or with organizations (the b2b
        # preset), the organizations' members.
        from cayu.cli.scaffold_organizations import organizations_project_files

        files.update(web_app_project_files(files=files, plan=plan))
        files.update(organizations_project_files(files=files, plan=plan))
        files.update(remembered_approvals_files(files, plan))
        return files
    files.update(
        {
            "configuration/settings.py": (
                files["configuration/settings.py"].rstrip() + _SERVICE_SETTINGS_APPEND
            ),
            "service.py": render(_SERVICE_PY),
            "tests/test_public_service_security.py": render(_SERVICE_SECURITY_TEST_PY),
            "README.md": files["README.md"] + _SERVICE_GUIDANCE,
            "AGENTS.md": files["AGENTS.md"] + _SERVICE_AGENTS_GUIDANCE,
        }
    )
    return files


def _private_files(plan: ApplicationPlan) -> tuple[str, ...]:
    return ("data/memory-evidence.key",) if "memory" in plan.capabilities else ()


def _plan_without(plan: ApplicationPlan, names: tuple[str, ...]) -> ApplicationPlan | None:
    """Return the same plan with ``names`` turned off, or None when the preset needs them."""

    defaults = set(preset_spec(plan.preset).default_capabilities)
    remaining = set(plan.capabilities) - set(names)
    try:
        reduced = normalize_application_plan(
            name=plan.name,
            agent_name=plan.agent_name,
            preset=plan.preset,
            provider=plan.provider,
            execution=plan.execution,
            with_capabilities=tuple(sorted(remaining - defaults)),
            without_capabilities=tuple(sorted(defaults - remaining)),
            ci=plan.ci,
        )
    except ScaffoldPlanError:
        return None
    return reduced if set(reduced.capabilities) == remaining else None


def capability_file_groups(plan: ApplicationPlan) -> list[dict[str, object]]:
    """Group a plan's files by the capability whose removal also removes them.

    Each group is measured by rendering the plan without that capability, so it
    shows exactly what the printed flag leaves out. Files no single choice
    removes are ``core``; they may still contain wiring a choice turns off.
    """

    defaults = set(preset_spec(plan.preset).default_capabilities)
    paths = project_file_paths(plan)
    private = set(_private_files(plan))
    removed_by: dict[str, tuple[set[str], set[str]]] = {}
    required: list[str] = []
    for spec in CAPABILITIES:
        if spec.name not in plan.capabilities:
            continue
        reduced = _plan_without(plan, capability_dependents(plan, spec.name))
        if reduced is None:
            required.append(spec.name)
            continue
        removed_by[spec.name] = (
            set(paths - project_file_paths(reduced)),
            private - set(_private_files(reduced)),
        )
    owned: dict[str, tuple[set[str], set[str]]] = {}
    for name, (files, private_files) in removed_by.items():
        own_files, own_private = set(files), set(private_files)
        for dependent in capability_dependents(plan, name):
            if dependent != name and dependent in removed_by:
                own_files -= removed_by[dependent][0]
                own_private -= removed_by[dependent][1]
        owned[name] = (own_files, own_private)
    owners: dict[str, tuple[str, ...]] = {}
    for path in sorted(paths | private):
        owners[path] = tuple(
            name for name, (files, private_files) in owned.items() if path in files | private_files
        )
    # Some files go only when every capability sharing them is turned off,
    # such as operations/approvals.py for approvals and human-input.
    joint: dict[str, tuple[str, ...]] = {}
    everything_off = _plan_without(
        plan, tuple(item for name in owned for item in capability_dependents(plan, name))
    )
    if everything_off is not None:
        gone = (paths | private) - project_file_paths(everything_off)
        gone -= set(_private_files(everything_off))
        for path in sorted(gone):
            sharing = tuple(
                spec.name
                for spec in CAPABILITIES
                if path in spec.owned_files and spec.name in owned
            )
            if not owners[path] and len(sharing) > 1:
                joint[path] = sharing

    def flag(names: tuple[str, ...]) -> str:
        ordered: list[str] = []
        for name in names:
            for item in (name, *capability_dependents(plan, name)):
                if item not in ordered:
                    ordered.append(item)
        turned_off = [item for item in ordered if item in defaults]
        added = [item for item in ordered if item not in defaults]
        parts = []
        if turned_off:
            parts.append("--without " + ",".join(turned_off))
        parts.extend(f"omit --with {item}" for item in added)
        return " and ".join(parts)

    def group(
        name: str,
        capabilities: tuple[str, ...],
        remove_with: str | None,
        selected_paths: list[str],
    ) -> dict[str, object]:
        return {
            "name": name,
            "capabilities": list(capabilities),
            "remove_with": remove_with,
            "required": name in required,
            "files": [path for path in selected_paths if path not in private],
            "private_files": [path for path in selected_paths if path in private],
        }

    groups = [
        group(
            "core",
            (),
            None,
            [path for path, items in owners.items() if not items and path not in joint],
        )
    ]
    for spec in CAPABILITIES:
        if spec.name in required:
            groups.append(group(spec.name, (spec.name,), None, []))
        elif spec.name in owned:
            groups.append(
                group(
                    spec.name,
                    (spec.name,),
                    flag((spec.name,)),
                    [path for path, items in owners.items() if items == (spec.name,)],
                )
            )
    together: dict[tuple[str, ...], list[str]] = {}
    for path, items in joint.items():
        together.setdefault(items, []).append(path)
    for items, joint_paths in together.items():
        groups.append(group("together", items, flag(items), joint_paths))
    shared: dict[tuple[str, ...], list[str]] = {}
    for path, items in owners.items():
        if len(items) > 1:
            # Also name capabilities that remove the file by forcing a dependent off.
            every = tuple(
                name
                for name, (files, private_files) in removed_by.items()
                if path in files | private_files
            )
            shared.setdefault(every, []).append(path)
    for items, shared_paths in shared.items():
        groups.append(
            group(
                "any",
                items,
                "--without any one of them"
                if all(item in defaults for item in items)
                else " or ".join(flag((item,)) for item in items),
                shared_paths,
            )
        )
    return groups


def _render_file_groups(groups: list[dict[str, object]]) -> list[str]:
    lines: list[str] = []
    for item in groups:
        files = cast("list[str]", item["files"])
        private_files = cast("list[str]", item["private_files"])
        count = f"{len(files)} file" + ("" if len(files) == 1 else "s")
        if private_files:
            count += f" and {len(private_files)} private"
        if item["name"] == "core":
            heading = f"core ({count}; generated with every capability choice)"
        elif item["required"]:
            heading = f"{item['name']} (required by this preset; no --without)"
        elif item["name"] == "together":
            capabilities = " and ".join(cast("list[str]", item["capabilities"]))
            heading = f"{capabilities} together ({count}; remove with {item['remove_with']})"
        elif item["name"] == "any":
            capabilities = ", ".join(cast("list[str]", item["capabilities"]))
            heading = f"needs all of {capabilities} ({count}; removed by {item['remove_with']})"
        elif not files and not private_files:
            heading = f"{item['name']} (no files of its own; to turn it off: {item['remove_with']})"
        else:
            heading = f"{item['name']} ({count}; remove with {item['remove_with']})"
        lines.append(f"  {heading}:")
        lines.extend(f"    create {path}" for path in files)
        lines.extend(
            f"    create private {path} (content generated on apply)" for path in private_files
        )
    return lines


def _new_error(*, code: str, message: str, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "error",
                    "error": {"code": code, "message": message},
                },
                sort_keys=True,
            )
        )
    else:
        print(f"error: {message}", file=sys.stderr)
    return 1


def _run_new_discovery(args: argparse.Namespace) -> int | None:
    requests = sum(
        (
            bool(args.list_presets),
            bool(args.list_capabilities),
            args.explain is not None,
        )
    )
    if requests == 0:
        return None
    if requests > 1:
        return _new_error(
            code="DISCOVERY_SELECTION_CONFLICT",
            message="choose only one of --list-presets, --list-capabilities, or --explain",
            as_json=args.json,
        )
    if args.list_presets:
        payload: object = {
            "schema_version": 1,
            "presets": [spec.as_dict() for spec in PRESETS],
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("Cayu application presets (cayu new NAME --preset PRESET):")
            for spec in PRESETS:
                print(f"  {spec.name:<12} {spec.summary}")
        return 0
    if args.list_capabilities:
        payload = {
            "schema_version": 1,
            "capabilities": [spec.as_dict() for spec in CAPABILITIES],
        }
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("Cayu application capabilities:")
            for spec in CAPABILITIES:
                print(f"  {spec.name:<14} {spec.status:<14} {spec.summary}")
        return 0
    try:
        spec = capability_spec(args.explain)
    except ScaffoldPlanError as exc:
        return _new_error(code=exc.code.upper(), message=str(exc), as_json=args.json)
    if args.json:
        print(
            json.dumps(
                {"schema_version": 1, "capability": spec.as_dict()}, indent=2, sort_keys=True
            )
        )
    else:
        print(f"{spec.name} ({spec.status})")
        print(spec.summary)
        print("Supported presets: " + ", ".join(spec.supported_presets))
        defaults = [preset.name for preset in PRESETS if spec.name in preset.default_capabilities]
        if defaults:
            print("On by default in: " + ", ".join(defaults))
        if spec.extension_presets:
            print("Explicit extension presets: " + ", ".join(spec.extension_presets))
            print("Declaration: [tool.cayu.scaffold].extensions (owning-module wiring required)")
            print("Guide: cayu guide applications#explicit-service-extensions")
        if spec.implied:
            print("Implies: " + ", ".join(spec.implied))
        if spec.conflicts:
            print("Conflicts with: " + ", ".join(spec.conflicts))
        if spec.files:
            print("Canonical homes: " + ", ".join(spec.files))
        if spec.owned_files:
            print(
                f"Removed by --without {spec.name} (when the preset turns it on by default): "
                + ", ".join(spec.owned_files)
            )
    return 0


def _resolve_new_plan(args: argparse.Namespace, *, name: str) -> ApplicationPlan:
    preset = args.preset or "agent"
    execution = args.execution or "none"
    if args.coding_toolchain is not None and execution != "docker":
        raise ScaffoldPlanError(
            "coding_toolchain_requires_docker",
            "--coding-toolchain requires --execution docker",
        )
    if args.coding_command_authority is not None and execution != "docker":
        raise ScaffoldPlanError(
            "coding_command_authority_requires_docker",
            "--coding-command-authority requires --execution docker",
        )
    agent_name = name if args.agent_name is None else args.agent_name
    return normalize_application_plan(
        name=name,
        agent_name=agent_name,
        preset=preset,
        provider=args.provider or "neutral",
        execution=execution,
        coding_toolchain=args.coding_toolchain,
        coding_command_authority=args.coding_command_authority,
        with_capabilities=tuple(args.with_capabilities),
        without_capabilities=tuple(args.without_capabilities),
        ci=args.ci or "github",
    )


def _agent_context(plan: ApplicationPlan) -> dict[str, object]:
    return {
        "instructions": "AGENTS.md",
        "cross_agent_bridge": "CLAUDE.md",
        "scaffold_contract": "pyproject.toml:[tool.cayu.scaffold]",
        "selected_plan": {
            "preset": plan.preset,
            "provider": plan.provider,
            "execution": plan.execution,
            "coding_toolchain": plan.coding_toolchain,
            "coding_command_authority": plan.coding_command_authority,
            "capabilities": list(plan.capabilities),
        },
        "authoring_map": "uv run --no-sync cayu guide authoring#cayu-map --json",
        "inspection": "uv run --no-sync cayu inspect --json",
        "verification_commands": list(plan.verification_commands()),
    }


def _initialize_coding_git(
    *,
    staging: Path,
    files: dict[str, str],
    git: str,
    hooks: Path,
    assert_staging_unchanged: Callable[[], object] | None = None,
) -> None:
    staging_identity = _scaffold_directory_identity(staging)
    git_env = _sanitized_scaffold_git_environment(cwd=staging)
    _run_scaffold_git_command(
        _safe_git_argv(
            git,
            "init",
            "-b",
            "main",
            f"--template={hooks}",
            hooks_dir=hooks,
        ),
        cwd=staging,
        env=git_env,
        expected_directory_identity=staging_identity,
        assert_directory_unchanged=assert_staging_unchanged,
    )
    repository_root = _run_scaffold_git_command(
        _safe_git_argv(git, "rev-parse", "--show-toplevel", hooks_dir=hooks),
        cwd=staging,
        env=git_env,
        expected_directory_identity=staging_identity,
        assert_directory_unchanged=assert_staging_unchanged,
    ).strip()
    try:
        resolved_repository_root = Path(repository_root).resolve(strict=True)
    except (OSError, ValueError):
        raise _ScaffoldCommandError("git repository root verification failed") from None
    if resolved_repository_root != staging.resolve(strict=True):
        raise _ScaffoldCommandError(
            "git repository authority escaped the scaffold staging directory"
        )
    _run_scaffold_git_command(
        _safe_git_argv(git, "add", "--force", "--", ".", hooks_dir=hooks),
        cwd=staging,
        env=git_env,
        expected_directory_identity=staging_identity,
        assert_directory_unchanged=assert_staging_unchanged,
    )
    tracked_output = _run_scaffold_git_command(
        _safe_git_argv(git, "ls-files", "--cached", "-z", "--", hooks_dir=hooks),
        cwd=staging,
        env=git_env,
        expected_directory_identity=staging_identity,
        assert_directory_unchanged=assert_staging_unchanged,
    )
    tracked_files = frozenset(path for path in tracked_output.split("\0") if path)
    if tracked_files != frozenset(files):
        raise _ScaffoldCommandError("git index does not contain the complete generated project")
    _run_scaffold_git_command(
        _safe_git_argv(
            git,
            "-c",
            "user.name=Cayu Scaffold",
            "-c",
            "user.email=scaffold@cayu.local",
            "commit",
            "-m",
            "Initial Cayu coding composition",
            hooks_dir=hooks,
        ),
        cwd=staging,
        env=git_env,
        expected_directory_identity=staging_identity,
        assert_directory_unchanged=assert_staging_unchanged,
    )


def _publish_new_project(
    *,
    target: Path,
    files: dict[str, str],
    plan: ApplicationPlan,
    target_not_empty: bool = False,
) -> None:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _tag_filesystem_operation(exc, "mkdir")
        raise
    _require_safe_scaffold_parent(target.parent)
    try:
        request_digest = _scaffold_publication_request_digest(
            files=files,
            plan=plan,
        )
        publish_guarded_tree(
            target,
            consumer="scaffold_new",
            request_digest=request_digest,
            policy=DestinationPolicy.ABSENT_OR_EMPTY,
            settle_active_operation=True,
            populate=lambda staging: _populate_scaffold_stage(
                staging=staging,
                files=files,
                plan=plan,
                hooks_parent=target.parent,
            ),
        )
    except BaseException as error:
        if isinstance(error, GuardedTreePublicationError):
            if error.code == "destination_not_empty" or (
                # A directory that held anything before this run and that its
                # publication receipt can't authorize (another request, or a
                # tree with links such as a uv cache) is simply not empty.
                target_not_empty
                and error.code
                in {"publication_request_conflict", "unsafe_tree_entry", "unsupported_tree_entry"}
            ):
                raise _ScaffoldTargetNotEmpty from None
            raise _translated_scaffold_publication_error(error, target=target) from error
        raise


def _render_new_receipt(
    *,
    target: Path,
    plan: ApplicationPlan,
    coding_toolchain: str | None,
) -> None:
    from cayu.cli.scaffold_ci import CI_WORKFLOW_PATH

    print(f"Scaffolded {target}/ — Cayu application convention {plan.convention}")
    print(f"  Plan: preset={plan.preset} provider={plan.provider} execution={plan.execution}")
    capabilities = ", ".join(plan.capabilities) if plan.capabilities else "none"
    print(f"  Capabilities: {capabilities}")
    if "memory" in plan.capabilities:
        print("  Private runtime state: data/memory-evidence.key (ignored; mode 0600 on POSIX)")
    print("  Agent instructions: AGENTS.md (CLAUDE.md imports the same contract)")
    print("  Scaffold contract: pyproject.toml [tool.cayu.scaffold]")
    if plan.ci == "github":
        print(f"  CI: {CI_WORKFLOW_PATH} (GitHub Actions; tests and `cayu check`, no secrets)")
    source_checkout = _cayu_source_checkout()
    if source_checkout is not None and _uses_cayu_source_checkout(plan):
        print(f"  Cayu source: {source_checkout.root} (local checkout, editable)")
    print(f"  cd {target}")
    if plan.preset == "coding" and plan.execution == "docker":
        print(
            "  Before proof: uv run --no-sync python build_coding_image.py --resolve-pins, "
            "then review docker-coding-build.json"
        )
    if plan.preset == "agent" and plan.execution == "docker":
        print(
            "  Execution: hardened Docker sandbox for the agent's own tools "
            "(network disabled; data/sandbox is synced to /workspace)"
        )
    for command in plan.verification_commands():
        label = (
            "Build and record image: "
            if command == "uv run --no-sync python build_coding_image.py"
            else ""
        )
        print(f"  {label}{command}")
    if ORGANIZATIONS in plan.capabilities:
        print(
            "  The tests that check one organization can't see another's data need PostgreSQL: "
            'eval "$(uv run --no-sync cayu dev postgres up --export)", then '
            "uv run --no-sync pytest "
            '(README, "Organizations and sharing")'
        )
    if plan.preset == "coding" and plan.execution == "docker":
        print(f"  Toolchain profile: {coding_toolchain or 'python'}")
        print(
            "  Execution: admitted trusted-repository Docker checks and commands (network disabled)"
        )
    if plan.preset == "coding":
        print(
            f"  Live run: uv run --no-sync python run.py --agent {plan.agent_name} "
            '--message "YOUR REQUEST"'
        )
    if plan.preset == "service":
        print("  Local public service: uv run --no-sync cayu serve --dev")
        print("  Product API: http://127.0.0.1:8000/api/operations")
        print("  Developer dashboard: http://127.0.0.1:8000/cayu/")
    else:
        print("  Local Developer dashboard: uv run --no-sync cayu serve --dev")
        print("  Open: http://127.0.0.1:8000/cayu/")
    if ORGANIZATIONS in plan.capabilities:
        print("  Web interface for the organizations' people: http://127.0.0.1:8000/")
    elif WEB_APP in plan.capabilities:
        print("  Web app for the Agent's operators: http://127.0.0.1:8000/")
    if plan.provider == "neutral":
        print("  Live provider: none selected; set CAYU_PROVIDER explicitly before `run.py`.")
    else:
        print(f"  Live provider: {plan.provider} (credentials authenticate this choice).")


def _new_command_arguments(args: argparse.Namespace, *, name: str) -> list[str]:
    arguments = [name]
    if args.agent_name is not None:
        arguments += ["--agent-name", args.agent_name]
    if args.dir != ".":
        arguments += ["--dir", args.dir]
    for flag, value in (
        ("--provider", args.provider),
        ("--preset", args.preset),
        ("--execution", args.execution),
        ("--coding-toolchain", args.coding_toolchain),
        ("--coding-command-authority", args.coding_command_authority),
        ("--ci", args.ci),
    ):
        if value is not None:
            arguments += [flag, value]
    for capability in args.with_capabilities:
        arguments += ["--with", capability]
    for capability in args.without_capabilities:
        arguments += ["--without", capability]
    if args.dry_run:
        arguments.append("--dry-run")
    if args.json:
        arguments.append("--json")
    return arguments


def _newer_release_notice(args: argparse.Namespace, *, name: str) -> dict[str, str] | None:
    """Warn on stderr when PyPI has a newer Cayu than the one scaffolding."""

    from cayu.cli._release_check import describe_newer_release, newer_release

    # A source checkout scaffolds projects that point at the checkout itself.
    if _cayu_source_checkout() is not None:
        return None
    newer = newer_release(_installed_cayu_version())
    if newer is None:
        return None
    command = f"uvx --from 'cayu=={newer.latest}' cayu new " + shlex.join(
        _new_command_arguments(args, name=name)
    )
    if sys.stderr is not None:
        with suppress(OSError, ValueError):
            print(
                f"cayu new: {describe_newer_release(newer)}\n"
                f"To scaffold with the latest release, run in a POSIX shell:\n  {command}",
                file=sys.stderr,
            )
    return {"installed": newer.installed, "latest": newer.latest, "command": command}


def _confirm_older_release(installed: str) -> bool:
    print(f"Continue with {installed} anyway? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        answer = input()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False
    return answer.strip().lower() in {"y", "yes"}


def run_new(args: argparse.Namespace) -> int:
    """Plan, render, validate, and atomically publish one Cayu application."""

    from cayu.cli._release_check import _is_terminal

    discovered = _run_new_discovery(args)
    if discovered is not None:
        return discovered
    if args.interactive and args.json:
        return _new_error(
            code="INTERACTIVE_JSON_CONFLICT",
            message="--interactive cannot be combined with --json",
            as_json=True,
        )
    if args.database is not None:
        print(
            "cayu new: --database is deprecated and ignored; every project selects "
            "PostgreSQL through CAYU_DATABASE_URL and uses local SQLite otherwise.",
            file=sys.stderr,
        )
    name = args.name
    if args.interactive:
        if not _is_terminal(sys.stdin):
            return _new_error(
                code="INTERACTIVE_TTY_REQUIRED",
                message="--interactive requires a terminal",
                as_json=False,
            )
        if name is None:
            name = input("Project name: ").strip()
    if name is None:
        return _new_error(
            code="PROJECT_NAME_REQUIRED",
            message="project name is required (or use a discovery option)",
            as_json=args.json,
        )
    if not _NAME_RE.fullmatch(name):
        return _new_error(
            code="INVALID_PROJECT_NAME",
            message=(
                f"invalid project name {name!r} "
                "(use letters, digits, '-' or '_', starting with a letter)"
            ),
            as_json=args.json,
        )
    try:
        plan = _resolve_new_plan(args, name=name)
    except ScaffoldPlanError as exc:
        return _new_error(code=exc.code.upper(), message=str(exc), as_json=args.json)
    if not _NAME_RE.fullmatch(plan.agent_name):
        return _new_error(
            code="INVALID_AGENT_NAME",
            message=(
                f"invalid agent name {plan.agent_name!r} "
                "(use letters, digits, '-' or '_', starting with a letter)"
            ),
            as_json=args.json,
        )

    target = Path(args.dir) / name
    if target.is_symlink():
        return _new_error(
            code="TARGET_IS_SYMLINK",
            message=f"{target} cannot be a symbolic link",
            as_json=args.json,
        )
    if target.exists() and not target.is_dir():
        return _new_error(
            code="TARGET_NOT_DIRECTORY",
            message=f"{target} already exists and is not a directory",
            as_json=args.json,
        )
    target_not_empty = target.exists() and any(target.iterdir())
    if args.dry_run and target_not_empty:
        return _new_error(
            code="TARGET_NOT_EMPTY",
            message=f"{target} already exists and is not empty",
            as_json=args.json,
        )
    newer = _newer_release_notice(args, name=name)
    if (
        newer is not None
        and not args.json
        and not args.dry_run
        and _is_terminal(sys.stdin)
        and _is_terminal(sys.stderr)
        and not _confirm_older_release(newer["installed"])
    ):
        print("cayu new: stopped; nothing was created.", file=sys.stderr)
        return 1
    try:
        files = project_files(
            name,
            coding_toolchain=args.coding_toolchain,
            coding_command_authority=args.coding_command_authority,
            application_plan=plan,
        )
    except (ScaffoldPlanError, ValueError) as exc:
        code = exc.code.upper() if isinstance(exc, ScaffoldPlanError) else "PLAN_RENDER_FAILED"
        return _new_error(code=code, message=str(exc), as_json=args.json)
    directories = {"data"}
    if "artifacts" in plan.capabilities:
        directories.add("data/artifacts")
    directories.update(parent for path in files if (parent := str(Path(path).parent)) != ".")
    groups = capability_file_groups(plan)
    plan_payload = plan.as_dict(
        files=tuple(sorted(files)),
        directories=tuple(sorted(directories)),
        private_files=_private_files(plan),
    )
    plan_payload["file_groups"] = groups
    payload: dict[str, object] = {
        "status": "planned" if args.dry_run else "created",
        "target": str(target),
        "plan": plan_payload,
        "agent_context": _agent_context(plan),
    }
    if newer is not None:
        payload["newer_release"] = newer
    if args.dry_run:
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"Plan for {target}/ ({len(files)} files, no writes):")
            print(f"  preset={plan.preset} provider={plan.provider} execution={plan.execution}")
            print("  capabilities: " + (", ".join(plan.capabilities) or "none"))
            for line in _render_file_groups(groups):
                print(line)
        return 0

    try:
        _publish_new_project(
            target=target,
            files=files,
            plan=plan,
            target_not_empty=target_not_empty,
        )
    except _ScaffoldCodingPreflightError as exc:
        return _new_error(
            code="CODING_PREFLIGHT_FAILED",
            message=_scaffold_error_message(exc),
            as_json=args.json,
        )
    except _ScaffoldTargetNotEmpty:
        return _new_error(
            code="TARGET_NOT_EMPTY",
            message=f"{target} already exists and is not empty",
            as_json=args.json,
        )
    except OSError as exc:
        return _new_error(
            code="SCAFFOLD_PUBLICATION_FAILED",
            message=_scaffold_publication_os_error_message(exc, target=target),
            as_json=args.json,
        )
    except (_ScaffoldCommandError, ValueError) as exc:
        return _new_error(
            code="SCAFFOLD_PUBLICATION_FAILED",
            message=f"could not publish scaffold: {_scaffold_error_message(exc)}",
            as_json=args.json,
        )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _render_new_receipt(
            target=target,
            plan=plan,
            coding_toolchain=args.coding_toolchain,
        )
    return 0
