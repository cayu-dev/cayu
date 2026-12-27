from __future__ import annotations

import json
import math
import ntpath
import posixpath
import shlex
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PureWindowsPath
from typing import Any

from cayu._validation import (
    json_utf8_size_within_limit,
    require_nonblank,
    require_unicode_scalar_text,
)
from cayu.runners.base import ExecCommand, ExecResult, RunnerUnavailableError
from cayu.tools._errors import (
    reject_unknown_tool_arguments,
    structured_invalid_arguments,
    tool_argument_validation,
)
from cayu.tools._execution_requirements import with_intrinsic_execution_requirements
from cayu.tools._runner import InvocationRunnerHandle, workspace_cwd_in_runner
from cayu.tools._terminal_bounds import (
    DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
    TERMINAL_PAYLOAD_FIT_MARGIN_BYTES,
    bounded_terminal_result,
    call_payload_bound,
    spec_with_terminal_payload_bound,
)
from cayu.tools.base import (
    Tool,
    ToolContext,
    ToolEffect,
    ToolExecutableRequirement,
    ToolExecutionRequirement,
    ToolResult,
    ToolRunnerCapabilityRequirement,
    ToolSpec,
)
from cayu.tools.display import ToolDisplay
from cayu.vaults.redaction import SecretRedactor

DEFAULT_SEARCH_LIMIT = 100
MAX_SEARCH_LIMIT = 500
DEFAULT_SEARCH_PREVIEW_LIMIT_BYTES = 500
MAX_SEARCH_PREVIEW_LIMIT_BYTES = 4 * 1024
DEFAULT_SEARCH_RESULT_LIMIT_BYTES = 20_000
MAX_SEARCH_RESULT_LIMIT_BYTES = 128 * 1024
MAX_SEARCH_ARGUMENT_BYTES = 4 * 1024
MAX_SEARCH_OFFSET = 10_000_000
MAX_SEARCH_PATTERNS = 10
MAX_SEARCH_CONTEXT_LINES = 10
DEFAULT_SEARCH_TIMEOUT_SECONDS = 30
MAX_SEARCH_TIMEOUT_SECONDS = 120
DEFAULT_SEARCH_CAPTURE_LIMIT_BYTES = 1024 * 1024
MAX_SEARCH_CAPTURE_LIMIT_BYTES = 4 * 1024 * 1024
DEFAULT_SEARCH_MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024
MAX_SEARCH_MAX_FILE_SIZE_BYTES = 64 * 1024 * 1024
DEFAULT_SEARCH_EXCLUDE_DIRECTORIES = (
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".next",
    ".venv",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "node_modules",
    "target",
    "vendor",
    "venv",
)
_MATCH_SEPARATOR = "\x1f"
_MATCH_SEPARATOR_ARG = r"\x1f"
_CONTEXT_SEPARATOR = "\x1e"
_CONTEXT_SEPARATOR_ARG = r"\x1e"
_PREVIEW_TRUNCATION_MARKER = " [match preview truncated]"
# Room in a scoped search's output for the listing's exit status.
_LISTING_STATUS_BYTES = 16
_SEARCH_TEXT_ARGUMENTS = frozenset(
    {
        "pattern",
        "patterns",
        "path",
        "glob",
        "mode",
        "limit",
        "offset",
        "case_sensitive",
        "context_lines",
    }
)


class _SearchEntryTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class _ParsedSearchMatch:
    value: dict[str, Any]
    line_truncated: bool = False


@dataclass(frozen=True)
class _ParsedSearchPage:
    matches: list[_ParsedSearchMatch]
    captured_entries: int


@dataclass(frozen=True)
class _BoundedSearchPage:
    matches: list[dict[str, Any]]
    content: str
    truncation_reasons: tuple[str, ...]
    next_offset: int | None
    projected_matches_bytes: int

    @property
    def truncated(self) -> bool:
        return bool(self.truncation_reasons)


def _search_text_tool_spec(*, default_limit: int, max_limit: int) -> ToolSpec:
    return ToolSpec(
        display=ToolDisplay(verb="Searched"),
        name="search_text",
        execution_requirements=(
            ToolExecutionRequirement(
                name="workspace_text_search",
                alternatives=(
                    ToolRunnerCapabilityRequirement(capability="workspace_text_search_v1"),
                    ToolExecutableRequirement(executable="rg"),
                ),
            ),
        ),
        effect=ToolEffect.NONE,
        description=(
            "Search text in the active runner workspace with bounded, pageable results. "
            "Use mode='files' to locate matching files before requesting content. "
            "Pass `patterns` to search for several regexes in one call; a line matches if any "
            "of them matches. In content mode, `context_lines` adds surrounding lines, which "
            "count toward `limit` and `offset`."
        ),
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                # Provider schemas can't say "one of", so a blank `pattern`, an
                # empty `patterns` or a repeated pattern reach the tool, which
                # accepts them.
                "pattern": {
                    "type": "string",
                    "maxLength": MAX_SEARCH_ARGUMENT_BYTES,
                    "description": "One regex. To search for several, use `patterns` instead.",
                },
                "patterns": {
                    "type": "array",
                    "maxItems": MAX_SEARCH_PATTERNS,
                    "items": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_SEARCH_ARGUMENT_BYTES,
                        "pattern": r"\S",
                    },
                    "description": (
                        "Several regexes instead of `pattern`; lines matching any. "
                        "Send `pattern` or `patterns`, not both."
                    ),
                },
                "path": {
                    "type": "string",
                    "maxLength": MAX_SEARCH_ARGUMENT_BYTES,
                    "default": ".",
                },
                "glob": {"type": "string", "maxLength": MAX_SEARCH_ARGUMENT_BYTES},
                "mode": {
                    "type": "string",
                    "enum": ["files", "content", "count"],
                    "default": "files",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": max_limit,
                    "default": default_limit,
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_SEARCH_OFFSET,
                    "default": 0,
                },
                "case_sensitive": {"type": "boolean", "default": True},
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": MAX_SEARCH_CONTEXT_LINES,
                    "default": 0,
                    "description": "Lines of context around each match in content mode.",
                },
            },
        },
    )


class SearchTextTool(Tool):
    """Bounded runner-backed workspace text search."""

    runs_in_place = True
    spec = _search_text_tool_spec(
        default_limit=DEFAULT_SEARCH_LIMIT,
        max_limit=MAX_SEARCH_LIMIT,
    )

    def _policy_argument_sets(self, arguments: dict) -> tuple[dict, ...]:
        patterns = arguments.get("patterns")
        if not isinstance(patterns, list) or not patterns:
            return (arguments,)
        return tuple({**arguments, "pattern": pattern} for pattern in patterns)

    def _execution_profile_material(self) -> dict[str, Any]:
        """Return the bounded configuration that governs search behavior."""

        material: dict[str, Any] = {
            "batch_pattern_policy_version": 1,
            "default_limit": self.default_limit,
            "max_limit": self.max_limit,
            "max_preview_bytes": self.max_preview_bytes,
            "max_result_bytes": self.max_result_bytes,
            "capture_limit_bytes": self.capture_limit_bytes,
            "max_file_size_bytes": self.max_file_size_bytes,
            "exclude_directories": list(self.exclude_directories),
            "protected_entry_names": list(self.protected_entry_names),
        }
        # A timeout that's hit changes the result, so a set one is pinned; the
        # default is left out so a Cayu release can change it without a new identity.
        if self.timeout_s != DEFAULT_SEARCH_TIMEOUT_SECONDS:
            material["timeout_s"] = self.timeout_s
        return material

    def __init__(
        self,
        *,
        default_limit: int = DEFAULT_SEARCH_LIMIT,
        max_limit: int = MAX_SEARCH_LIMIT,
        max_preview_bytes: int = DEFAULT_SEARCH_PREVIEW_LIMIT_BYTES,
        max_result_bytes: int = DEFAULT_SEARCH_RESULT_LIMIT_BYTES,
        timeout_s: int = DEFAULT_SEARCH_TIMEOUT_SECONDS,
        capture_limit_bytes: int = DEFAULT_SEARCH_CAPTURE_LIMIT_BYTES,
        max_file_size_bytes: int = DEFAULT_SEARCH_MAX_FILE_SIZE_BYTES,
        exclude_directories: Iterable[str] = DEFAULT_SEARCH_EXCLUDE_DIRECTORIES,
        protected_entry_names: Iterable[str] = (),
        spec: ToolSpec | None = None,
        max_terminal_payload_bytes: int | None = None,
    ) -> None:
        self.default_limit = _configuration_int(
            default_limit,
            "default_limit",
            maximum=MAX_SEARCH_LIMIT,
        )
        self.max_limit = _configuration_int(
            max_limit,
            "max_limit",
            maximum=MAX_SEARCH_LIMIT,
        )
        if self.default_limit > self.max_limit:
            raise ValueError("default_limit must be less than or equal to max_limit.")
        self.max_preview_bytes = _configuration_int(
            max_preview_bytes,
            "max_preview_bytes",
            minimum=len(_PREVIEW_TRUNCATION_MARKER.encode("utf-8")) + 1,
            maximum=MAX_SEARCH_PREVIEW_LIMIT_BYTES,
        )
        self.max_result_bytes = _configuration_int(
            max_result_bytes,
            "max_result_bytes",
            minimum=128,
            maximum=MAX_SEARCH_RESULT_LIMIT_BYTES,
        )
        if self.max_result_bytes < self.max_preview_bytes + 64:
            raise ValueError("max_result_bytes must be at least max_preview_bytes + 64.")
        self.timeout_s = _configuration_int(
            timeout_s,
            "timeout_s",
            maximum=MAX_SEARCH_TIMEOUT_SECONDS,
        )
        self.capture_limit_bytes = _configuration_int(
            capture_limit_bytes,
            "capture_limit_bytes",
            minimum=1024,
            maximum=MAX_SEARCH_CAPTURE_LIMIT_BYTES,
        )
        self.max_file_size_bytes = _configuration_int(
            max_file_size_bytes,
            "max_file_size_bytes",
            maximum=MAX_SEARCH_MAX_FILE_SIZE_BYTES,
        )
        self.exclude_directories = _validate_exclude_directories(exclude_directories)
        self.protected_entry_names = _validate_protected_entry_names(protected_entry_names)
        default_spec = _search_text_tool_spec(
            default_limit=self.default_limit,
            max_limit=self.max_limit,
        )
        spec = spec_with_terminal_payload_bound(
            with_intrinsic_execution_requirements(
                default_spec if spec is None else spec,
                default_spec.execution_requirements,
            ),
            max_terminal_payload_bytes,
            default=DEFAULT_TEXT_TOOL_TERMINAL_PAYLOAD_BYTES,
        )
        # Pages are sized to the terminal bound before their continuation is
        # computed; content and matches each use up to max_result_bytes, and
        # the echoed arguments take the rest.
        self.max_result_bytes = self._page_bytes(spec.max_terminal_payload_bytes)
        super().__init__(spec)

    def _page_bytes(self, terminal_bound: int | None) -> int:
        if terminal_bound is None:
            return self.max_result_bytes
        return max(
            self.max_preview_bytes + 64,
            min(
                self.max_result_bytes,
                (terminal_bound - TERMINAL_PAYLOAD_FIT_MARGIN_BYTES) // 4,
            ),
        )

    @bounded_terminal_result
    @structured_invalid_arguments
    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        with tool_argument_validation():
            reject_unknown_tool_arguments(args, allowed=_SEARCH_TEXT_ARGUMENTS)
        max_result_bytes = self._page_bytes(call_payload_bound(self, ctx))
        runner = ctx.runner
        if runner is None:
            return ToolResult(
                content="No runner configured for this tool call.",
                structured={"error": "runner_unavailable"},
                is_error=True,
            )
        with tool_argument_validation():
            patterns = _search_patterns(args)
            path = _validate_search_path(_optional_text(args, "path", default="."))
            glob = _optional_nullable_text(args, "glob")
            if glob is not None:
                glob = _validate_search_glob(glob)
            mode = _optional_text(args, "mode", default="files")
            if mode not in {"files", "content", "count"}:
                raise ValueError("Tool argument `mode` must be one of: files, content, count.")
            limit = _optional_int(args, "limit", default=self.default_limit, minimum=1)
            if limit > self.max_limit:
                raise ValueError(f"Tool argument `limit` must be at most {self.max_limit}.")
            offset = _optional_int(args, "offset", default=0, minimum=0)
            if offset > MAX_SEARCH_OFFSET:
                raise ValueError(f"Tool argument `offset` must be at most {MAX_SEARCH_OFFSET}.")
            case_sensitive = _optional_bool(args, "case_sensitive", default=True)
            context_lines = _optional_int(args, "context_lines", default=0, minimum=0)
            if context_lines > MAX_SEARCH_CONTEXT_LINES:
                raise ValueError(
                    f"Tool argument `context_lines` must be at most {MAX_SEARCH_CONTEXT_LINES}."
                )
            if context_lines and mode != "content":
                raise ValueError("Tool argument `context_lines` is only valid in content mode.")

        excluded_path = _matching_excluded_directory(
            path,
            self.exclude_directories,
        )
        if excluded_path is not None:
            return ToolResult(
                content=_bounded_message(
                    f"Search path is inside the excluded `{excluded_path}` directory. "
                    "Narrow the search elsewhere or change the tool registration.",
                    max_result_bytes,
                ),
                structured={
                    "error": "search_path_excluded",
                    "path": path,
                    "excluded_directory": excluded_path,
                },
                is_error=True,
            )
        protected_path = _matching_protected_entry(path, self.protected_entry_names)
        if protected_path is not None:
            return ToolResult(
                content=_bounded_message(
                    f"Search path contains the protected `{protected_path}` entry. "
                    "Narrow the search elsewhere or change the tool registration.",
                    max_result_bytes,
                ),
                structured={
                    "error": "search_path_protected",
                    "path": path,
                    "protected_entry": protected_path,
                },
                is_error=True,
            )

        scope_globs = _search_scope_globs(path, glob)
        visible_paths: set[str] | None = None
        started_at = time.monotonic()
        cwd = _workspace_folder(ctx, runner)
        argv = [
            "rg",
            "--no-config",
            "--hidden",
            "--no-require-git",
            "--sort",
            "path",
            "--color",
            "never",
            "--max-filesize",
            str(self.max_file_size_bytes),
        ]
        if mode == "files":
            argv.extend(["--files-with-matches", "--null"])
        elif mode == "content":
            argv.extend(
                [
                    "--with-filename",
                    "--line-number",
                    "--null",
                    "--field-match-separator",
                    _MATCH_SEPARATOR_ARG,
                    "--max-columns",
                    str(self.max_preview_bytes),
                    "--max-columns-preview",
                ]
            )
            if context_lines:
                argv.extend(
                    [
                        "--context",
                        str(context_lines),
                        "--field-context-separator",
                        _CONTEXT_SEPARATOR_ARG,
                        "--no-context-separator",
                    ]
                )
        else:
            argv.extend(["--with-filename", "--count-matches", "--null"])
        if not case_sensitive:
            argv.append("--ignore-case")
        for scope_glob in scope_globs:
            argv.extend(["--glob", scope_glob])
        _append_search_exclusions(
            argv,
            exclude_directories=self.exclude_directories,
            protected_entry_names=self.protected_entry_names,
        )
        if len(patterns) == 1:
            argv.extend(["--", patterns[0], "."])
        else:
            for pattern in patterns:
                argv.extend(["--regexp", pattern])
            argv.extend(["--", "."])
        if scope_globs:
            # A scope glob overrides ignore rules in ripgrep, so the files it may
            # report are first listed without one. Both run in one command.
            combined = await _run_search_command(
                ctx,
                runner,
                ExecCommand.bash(
                    _scoped_search_script(
                        _file_listing_argv(
                            exclude_directories=self.exclude_directories,
                            protected_entry_names=self.protected_entry_names,
                            max_file_size_bytes=self.max_file_size_bytes,
                        ),
                        argv,
                    )
                ),
                timeout_s=self.timeout_s,
                cwd=cwd,
                output_limit_bytes=2 * self.capture_limit_bytes + _LISTING_STATUS_BYTES,
                max_result_bytes=max_result_bytes,
                started_at=started_at,
            )
            if isinstance(combined, ToolResult):
                return combined
            visible_result, raw, search_cut_short = _split_scoped_search(
                _require_exec_result(combined),
                capture_limit_bytes=self.capture_limit_bytes,
            )
            visible_failure = _preflight_search_failure(
                visible_result,
                max_result_bytes=max_result_bytes,
                timeout_s=self.timeout_s,
                duration_ms=_elapsed_ms(started_at),
            )
            if visible_failure is not None:
                return visible_failure
            if visible_result.stdout_truncated:
                return _search_scope_exhausted_result(
                    phase="visibility",
                    result=visible_result,
                    duration_ms=_elapsed_ms(started_at),
                    max_result_bytes=max_result_bytes,
                )
            visible_paths = set(_iter_file_paths(visible_result.stdout))
            assert raw is not None
            if search_cut_short:
                # The transport's output cap, shared by both parts, cut the
                # search before its own capture limit: run it again alone.
                remaining_s = math.floor(started_at + self.timeout_s - time.monotonic())
                if remaining_s <= 0:
                    return _search_failure_result(
                        ExecResult(exit_code=-1, timed_out=True),
                        max_result_bytes=max_result_bytes,
                        timeout_s=self.timeout_s,
                        duration_ms=_elapsed_ms(started_at),
                        artifacts=[],
                        artifacts_truncated=False,
                    )
                raw = await _run_search_command(
                    ctx,
                    runner,
                    ExecCommand.process(*argv),
                    timeout_s=remaining_s,
                    cwd=cwd,
                    output_limit_bytes=self.capture_limit_bytes,
                    max_result_bytes=max_result_bytes,
                    started_at=started_at,
                )
                if isinstance(raw, ToolResult):
                    return raw
        else:
            raw = await _run_search_command(
                ctx,
                runner,
                ExecCommand.process(*argv),
                timeout_s=self.timeout_s,
                cwd=cwd,
                output_limit_bytes=self.capture_limit_bytes,
                max_result_bytes=max_result_bytes,
                started_at=started_at,
            )
            if isinstance(raw, ToolResult):
                return raw
        duration_ms = _elapsed_ms(started_at)
        result = _require_exec_result(raw)
        artifacts, artifacts_truncated = _bounded_runner_artifacts(
            result.artifacts,
            max_bytes=max_result_bytes,
        )
        if result.timed_out or result.cancelled or result.exit_code not in {0, 1}:
            return _search_failure_result(
                result,
                max_result_bytes=max_result_bytes,
                timeout_s=self.timeout_s,
                duration_ms=duration_ms,
                artifacts=artifacts,
                artifacts_truncated=artifacts_truncated,
                pattern=patterns[0] if len(patterns) == 1 else "",
            )

        parsed_page = _parse_search_page(
            mode,
            result.stdout,
            offset=offset,
            limit=limit,
            max_preview_bytes=self.max_preview_bytes,
            allowed_paths=visible_paths,
            include_context=context_lines > 0,
        )
        stdout_bytes = (
            result.stdout_bytes
            if result.stdout_bytes is not None
            else len(result.stdout.encode("utf-8"))
        )
        if result.stdout_truncated and offset >= parsed_page.captured_entries:
            return ToolResult(
                content=_bounded_message(
                    "Search output reached its capture limit before the requested offset. "
                    "Use a narrower path, glob, or pattern.",
                    max_result_bytes,
                ),
                structured={
                    "error": "search_capture_exhausted",
                    "mode": mode,
                    "offset": offset,
                    "captured_entries": parsed_page.captured_entries,
                    "stdout_bytes": stdout_bytes,
                    "duration_ms": duration_ms,
                    **({"artifacts_truncated": True} if artifacts_truncated else {}),
                },
                artifacts=artifacts,
                is_error=True,
            )
        try:
            bounded_page = _bounded_page(
                mode,
                parsed_page,
                offset=offset,
                limit=limit,
                max_result_bytes=max_result_bytes,
                runner_truncated=result.stdout_truncated,
            )
        except _SearchEntryTooLargeError:
            return ToolResult(
                content=_bounded_message(
                    "The next search entry exceeds the configured result byte limit. "
                    "Use a narrower path or glob, or raise the registration-time limit.",
                    max_result_bytes,
                ),
                structured={
                    "error": "search_entry_too_large",
                    "mode": mode,
                    "offset": offset,
                    "limit": limit,
                    "stdout_bytes": stdout_bytes,
                    "duration_ms": duration_ms,
                    **({"artifacts_truncated": True} if artifacts_truncated else {}),
                },
                artifacts=artifacts,
                is_error=True,
            )
        return ToolResult(
            content=bounded_page.content,
            structured={
                "mode": mode,
                **({"pattern": patterns[0]} if len(patterns) == 1 else {"patterns": patterns}),
                "path": path,
                "glob": glob,
                "matches": bounded_page.matches,
                "returned": len(bounded_page.matches),
                "offset": offset,
                "limit": limit,
                "truncated": bounded_page.truncated,
                "truncation_reasons": list(bounded_page.truncation_reasons),
                "next_offset": bounded_page.next_offset,
                "stdout_bytes": stdout_bytes,
                "projected_content_bytes": len(bounded_page.content.encode("utf-8")),
                "projected_matches_bytes": bounded_page.projected_matches_bytes,
                "duration_ms": duration_ms,
                **({"artifacts_truncated": True} if artifacts_truncated else {}),
            },
            artifacts=artifacts,
        )


def _search_patterns(args: dict[str, Any]) -> list[str]:
    # Models that fill in every field send both forms. A blank `pattern`, an
    # empty `patterns`, or a `pattern` repeated in `patterns` is not a conflict.
    # Policy checks every entry of `patterns`, so `pattern` must be among them.
    values = args.get("patterns")
    if values is not None and type(values) is not list:
        raise ValueError("Tool argument `patterns` must be an array.")
    pattern = args.get("pattern")
    if not values:
        if pattern is None:
            raise ValueError("Tool arguments must include `pattern` or `patterns`.")
        return [_required_text(args, "pattern")]
    if len(values) > MAX_SEARCH_PATTERNS:
        raise ValueError(
            f"Tool argument `patterns` must contain at most {MAX_SEARCH_PATTERNS} items."
        )
    patterns = [_required_text({"patterns": value}, "patterns") for value in values]
    if pattern is not None:
        if type(pattern) is not str:
            raise ValueError("Tool argument `pattern` must be a string.")
        if pattern.strip() and pattern not in patterns:
            raise ValueError(
                "Tool argument `pattern` is not one of `patterns`. Send one regex in "
                "`pattern`, or every regex in `patterns` and leave `pattern` out."
            )
    return patterns


def _required_text(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return _validate_no_nul(
        require_unicode_scalar_text(require_nonblank(value, key), key),
        key,
    )


def _optional_text(args: dict[str, Any], key: str, *, default: str) -> str:
    value = args.get(key, default)
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return _validate_no_nul(
        require_unicode_scalar_text(require_nonblank(value, key), key),
        key,
    )


def _optional_nullable_text(args: dict[str, Any], key: str) -> str | None:
    value = args.get(key)
    if value is None:
        return None
    if type(value) is not str:
        raise ValueError(f"Tool argument `{key}` must be a string.")
    return _validate_no_nul(
        require_unicode_scalar_text(require_nonblank(value, key), key),
        key,
    )


def _optional_int(
    args: dict[str, Any],
    key: str,
    *,
    default: int,
    minimum: int,
) -> int:
    value = args.get(key, default)
    if type(value) is not int:
        raise ValueError(f"Tool argument `{key}` must be an integer.")
    if value < minimum:
        raise ValueError(f"Tool argument `{key}` must be at least {minimum}.")
    return value


def _optional_bool(args: dict[str, Any], key: str, *, default: bool) -> bool:
    value = args.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"Tool argument `{key}` must be a boolean.")
    return value


def _require_exec_result(value: object) -> ExecResult:
    if type(value) is not ExecResult:
        raise TypeError("Runner.exec must return an ExecResult.")
    return value


def _workspace_folder(ctx: ToolContext, runner: Any) -> str | None:
    """The folder the workspace's paths start from, when it isn't the runner's own.

    ``None`` searches where the runner starts: there is no workspace, it is the runner's
    whole folder, or nothing shows that it is a folder of this runner.
    """

    if type(runner) is InvocationRunnerHandle:
        folder = runner.authenticated_workspace_cwd(ctx.workspace)
    else:
        folder = workspace_cwd_in_runner(ctx.workspace, runner)
    return None if folder is None or folder == runner.resolve_cwd(None) else folder


async def _run_search_command(
    ctx: ToolContext,
    runner: Any,
    command: ExecCommand,
    *,
    timeout_s: int,
    cwd: str | None,
    output_limit_bytes: int,
    max_result_bytes: int,
    started_at: float,
) -> ExecResult | ToolResult:
    try:
        raw = await runner.exec(
            command,
            **({} if cwd is None else {"cwd": cwd}),
            timeout_s=timeout_s,
            output_limit_bytes=output_limit_bytes,
        )
    except RunnerUnavailableError as exc:
        diagnostic, diagnostic_truncated = _bounded_runner_diagnostic(
            exc.diagnostic,
            max_bytes=max_result_bytes,
        )
        return ToolResult(
            content="Runner is unavailable for text search.",
            structured={
                "error": "runner_unavailable",
                "diagnostic": diagnostic,
                "duration_ms": _elapsed_ms(started_at),
                **({"diagnostic_truncated": True} if diagnostic_truncated else {}),
            },
            artifacts=[diagnostic],
            is_error=True,
        )
    return _require_exec_result(raw)


def _file_listing_argv(
    *,
    exclude_directories: tuple[str, ...],
    protected_entry_names: tuple[str, ...],
    max_file_size_bytes: int,
) -> list[str]:
    argv = [
        "rg",
        "--no-config",
        "--hidden",
        "--no-require-git",
        "--sort",
        "path",
        "--files",
        "--null",
        "--max-filesize",
        str(max_file_size_bytes),
    ]
    _append_search_exclusions(
        argv,
        exclude_directories=exclude_directories,
        protected_entry_names=protected_entry_names,
    )
    argv.extend(["--", "."])
    return argv


def _scoped_search_script(listing_argv: list[str], search_argv: list[str]) -> str:
    """Run the file listing, then the search, reporting the listing's exit status between.

    The listing's NUL-terminated paths are followed by ``NUL <status> NUL``;
    the search runs only when the listing succeeded.
    """

    return (
        f"{shlex.join(listing_argv)}\n"
        "status=$?\n"
        "printf '\\000%s\\000' \"$status\"\n"
        'if [ "$status" -gt 1 ]; then exit "$status"; fi\n'
        f"exec {shlex.join(search_argv)}\n"
    )


def _split_scoped_search(
    result: ExecResult, *, capture_limit_bytes: int
) -> tuple[ExecResult, ExecResult | None, bool]:
    """Split a scoped search's result into the listing's and the search's.

    Each part's output is held to ``capture_limit_bytes``, as if it had run
    alone. The search's result is ``None`` when the listing did not succeed.
    The flag says the runner cut the search's output short of that limit, as
    a transport whose output cap both parts share can.
    """

    stdout = result.stdout
    # Paths are never empty, so the listing ends where an empty entry would be.
    boundary = 0 if stdout.startswith("\0") else stdout.find("\0\0") + 1
    status_end = stdout.find("\0", boundary + 1) if stdout[boundary : boundary + 1] == "\0" else -1
    status = stdout[boundary + 1 : status_end] if status_end > boundary else ""
    if not status.isdigit():
        # The listing never finished: it timed out, was cancelled, overflowed
        # the output, or the script could not run.
        failed = result.timed_out or result.cancelled or result.stdout_truncated
        return (
            result.model_copy(
                update={
                    "exit_code": result.exit_code
                    if failed or result.exit_code not in {0, 1}
                    else -1,
                    "stdout_truncated": result.stdout_truncated
                    or len(stdout.encode("utf-8")) > capture_limit_bytes,
                }
            ),
            None,
            False,
        )
    listing_stdout = stdout[:boundary]
    listing_bytes = len(listing_stdout.encode("utf-8"))
    listing = result.model_copy(
        update={
            "stdout": listing_stdout,
            "exit_code": int(status),
            "timed_out": False,
            "cancelled": False,
            "stdout_truncated": listing_bytes > capture_limit_bytes,
            "stdout_bytes": listing_bytes,
        }
    )
    if int(status) > 1:
        return listing, None, False
    search_stdout = stdout[status_end + 1 :].encode("utf-8")
    search_bytes = len(search_stdout)
    if result.stdout_bytes is not None:
        prefix_bytes = len(stdout[: status_end + 1].encode("utf-8"))
        search_bytes = max(search_bytes, result.stdout_bytes - prefix_bytes)
    search = result.model_copy(
        update={
            "stdout": search_stdout[:capture_limit_bytes].decode("utf-8", errors="replace"),
            "stdout_truncated": result.stdout_truncated or len(search_stdout) > capture_limit_bytes,
            "stdout_bytes": search_bytes,
        }
    )
    cut_short = (
        result.stdout_truncated
        and not (result.timed_out or result.cancelled)
        and len(search_stdout) < capture_limit_bytes
    )
    return listing, search, cut_short


def _append_search_exclusions(
    argv: list[str],
    *,
    exclude_directories: tuple[str, ...],
    protected_entry_names: tuple[str, ...],
) -> None:
    """Append directory-only and case-insensitive protected-entry exclusions."""

    for directory in exclude_directories:
        argv.extend(["--glob", f"!{directory}/**"])
        argv.extend(["--glob", f"!**/{directory}/**"])
    for entry in protected_entry_names:
        argv.extend(["--iglob", f"!{entry}"])
        argv.extend(["--iglob", f"!**/{entry}"])
        argv.extend(["--iglob", f"!{entry}/**"])
        argv.extend(["--iglob", f"!**/{entry}/**"])


def _preflight_search_failure(
    result: ExecResult,
    *,
    max_result_bytes: int,
    timeout_s: int,
    duration_ms: int,
) -> ToolResult | None:
    if not (result.timed_out or result.cancelled or result.exit_code not in {0, 1}):
        return None
    artifacts, artifacts_truncated = _bounded_runner_artifacts(
        result.artifacts,
        max_bytes=max_result_bytes,
    )
    return _search_failure_result(
        result,
        max_result_bytes=max_result_bytes,
        timeout_s=timeout_s,
        duration_ms=duration_ms,
        artifacts=artifacts,
        artifacts_truncated=artifacts_truncated,
    )


def _search_scope_exhausted_result(
    *,
    phase: str,
    result: ExecResult,
    duration_ms: int,
    max_result_bytes: int,
) -> ToolResult:
    artifacts, artifacts_truncated = _bounded_runner_artifacts(
        result.artifacts,
        max_bytes=max_result_bytes,
    )
    return ToolResult(
        content=_bounded_message(
            "Search scope contains too many paths for bounded resolution. "
            "Use a narrower path or glob.",
            max_result_bytes,
        ),
        structured={
            "error": "search_scope_exhausted",
            "phase": phase,
            "stdout_bytes": (
                result.stdout_bytes
                if result.stdout_bytes is not None
                else len(result.stdout.encode("utf-8"))
            ),
            "duration_ms": duration_ms,
            **({"artifacts_truncated": True} if artifacts_truncated else {}),
        },
        artifacts=artifacts,
        is_error=True,
    )


def _iter_file_paths(output: str) -> Iterable[str]:
    cursor = 0
    while cursor < len(output):
        path_end = output.find("\0", cursor)
        if path_end < 0:
            break
        if path_end > cursor:
            yield _workspace_relative_path(output[cursor:path_end])
        cursor = path_end + 1


def _parse_search_page(
    mode: str,
    output: str,
    *,
    offset: int,
    limit: int,
    max_preview_bytes: int,
    allowed_paths: set[str] | None = None,
    include_context: bool = False,
) -> _ParsedSearchPage:
    if mode == "files":
        parsed_matches = _iter_file_matches(output)
    elif mode == "content":
        parsed_matches = _iter_content_matches(
            output,
            max_preview_bytes=max_preview_bytes,
            include_context=include_context,
        )
    else:
        parsed_matches = _iter_count_matches(output)
    page: list[_ParsedSearchMatch] = []
    captured_entries = 0
    for match in parsed_matches:
        if allowed_paths is not None and match.value["path"] not in allowed_paths:
            continue
        if captured_entries >= offset and len(page) < limit:
            page.append(match)
        captured_entries += 1
        if captured_entries > offset + limit:
            break
    return _ParsedSearchPage(matches=page, captured_entries=captured_entries)


def _iter_content_matches(
    output: str,
    *,
    max_preview_bytes: int,
    include_context: bool = False,
) -> Iterable[_ParsedSearchMatch]:
    separators = {_MATCH_SEPARATOR, _CONTEXT_SEPARATOR} if include_context else {_MATCH_SEPARATOR}
    cursor = 0
    while cursor < len(output):
        path_end = output.find("\0", cursor)
        if path_end < 0:
            break
        record_end = output.find("\n", path_end + 1)
        if record_end < 0:
            break
        record = output[path_end + 1 : record_end]
        digits = len(record) - len(record.lstrip("0123456789"))
        separator = record[digits : digits + 1]
        if not digits or separator not in separators:
            cursor = record_end + 1
            continue
        line = int(record[:digits])
        preview = record[digits + 1 :]
        preview, line_truncated = _truncate_utf8(
            preview,
            max_preview_bytes,
            marker=_PREVIEW_TRUNCATION_MARKER,
        )
        value: dict[str, Any] = {
            "path": _workspace_relative_path(output[cursor:path_end]),
            "line": line,
            "preview": preview,
        }
        if separator == _CONTEXT_SEPARATOR:
            value["context"] = True
        yield _ParsedSearchMatch(value=value, line_truncated=line_truncated)
        cursor = record_end + 1


def _iter_file_matches(output: str) -> Iterable[_ParsedSearchMatch]:
    for path in _iter_file_paths(output):
        yield _ParsedSearchMatch(value={"path": path})


def _iter_count_matches(output: str) -> Iterable[_ParsedSearchMatch]:
    cursor = 0
    while cursor < len(output):
        path_end = output.find("\0", cursor)
        if path_end < 0:
            break
        record_end = output.find("\n", path_end + 1)
        if record_end < 0:
            break
        try:
            count = int(output[path_end + 1 : record_end])
        except ValueError:
            cursor = record_end + 1
            continue
        yield _ParsedSearchMatch(
            value={"path": _workspace_relative_path(output[cursor:path_end]), "count": count}
        )
        cursor = record_end + 1


def _render_matches(mode: str, matches: list[dict[str, Any]]) -> str:
    if mode == "files":
        return "\n".join(match["path"] for match in matches)
    if mode == "content":
        return "\n".join(
            f"{match['path']}{'-' if match.get('context') else ':'}{match['line']}"
            f"{'-' if match.get('context') else ':'}{match['preview']}"
            for match in matches
        )
    return "\n".join(f"{match['path']}:{match['count']}" for match in matches)


def _bounded_page(
    mode: str,
    parsed_page: _ParsedSearchPage,
    *,
    offset: int,
    limit: int,
    max_result_bytes: int,
    runner_truncated: bool,
) -> _BoundedSearchPage:
    candidates = parsed_page.matches
    for returned in range(len(candidates), -1, -1):
        if candidates and returned == 0:
            continue
        parsed_matches = candidates[:returned]
        page = [match.value for match in parsed_matches]
        output_truncated = returned < len(candidates)
        has_more = parsed_page.captured_entries > offset + returned
        line_truncated = any(match.line_truncated for match in parsed_matches)
        reasons: list[str] = ["line"] if line_truncated else []
        if (
            not output_truncated
            and returned == limit
            and parsed_page.captured_entries > offset + returned
        ):
            reasons.append("limit")
        if output_truncated:
            reasons.append("output")
        if runner_truncated:
            reasons.append("runner_output")
        next_offset = offset + returned if has_more and page else None
        content = _render_matches(mode, page) if page else "No matches."
        if reasons:
            content += "\n\n" + _render_search_metadata(
                returned=returned,
                reasons=reasons,
                next_offset=next_offset,
            )
        projected_matches_bytes = len(
            json.dumps(page, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        if (
            len(content.encode("utf-8")) <= max_result_bytes
            and projected_matches_bytes <= max_result_bytes
        ):
            return _BoundedSearchPage(
                matches=page,
                content=content,
                truncation_reasons=tuple(reasons),
                next_offset=next_offset,
                projected_matches_bytes=projected_matches_bytes,
            )
    raise _SearchEntryTooLargeError


def _render_search_metadata(
    *,
    returned: int,
    reasons: list[str],
    next_offset: int | None,
) -> str:
    rendered_next_offset = "none" if next_offset is None else str(next_offset)
    return (
        f"[search metadata: returned={returned}; truncated=true; "
        f"reasons={','.join(reasons)}; next_offset={rendered_next_offset}]"
    )


def _truncate_utf8(value: str, maximum: int, *, marker: str) -> tuple[str, bool]:
    return SecretRedactor().redact_text_bounded_with_marker(
        value,
        max_bytes=maximum,
        truncation_marker=marker,
    )


def _bounded_message(value: str, maximum: int) -> str:
    content, _ = _truncate_utf8(
        value,
        maximum,
        marker="\n[search message truncated]",
    )
    return content


def _configuration_int(
    value: object,
    field_name: str,
    *,
    minimum: int = 1,
    maximum: int,
) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{field_name} must be at least {minimum}.")
    if value > maximum:
        raise ValueError(f"{field_name} must be at most {maximum}.")
    return value


def _workspace_relative_path(path: str) -> str:
    path = path.encode("utf-8", errors="replace").decode("utf-8")
    while path.startswith("./"):
        path = path[2:]
    return path


def _validate_search_path(path: str) -> str:
    windows_path = PureWindowsPath(path)
    if (
        posixpath.isabs(path)
        or windows_path.is_absolute()
        or windows_path.drive
        or windows_path.root
    ):
        raise ValueError("Search path must be relative to the runner workspace.")
    normalized = posixpath.normpath(path)
    windows_normalized = ntpath.normpath(path)
    if (
        normalized == ".."
        or normalized.startswith("../")
        or windows_normalized == ".."
        or windows_normalized.startswith("..\\")
    ):
        raise ValueError("Search path escapes the runner workspace.")
    return normalized


def _validate_search_glob(value: str) -> str:
    if value.startswith("!"):
        raise ValueError("Tool argument `glob` must be an inclusion glob.")
    windows_path = PureWindowsPath(value)
    if posixpath.isabs(value) or windows_path.is_absolute() or windows_path.drive:
        raise ValueError("Tool argument `glob` must be workspace-relative.")
    if any(part == ".." for part in value.replace("\\", "/").split("/")):
        raise ValueError("Tool argument `glob` must not contain parent traversal.")
    _validate_balanced_glob_operators(value)
    _validate_glob_character_ranges(value)
    return value


def _search_scope_globs(path: str, glob: str | None) -> tuple[str, ...]:
    if path == ".":
        return () if glob is None else (glob,)
    escaped_path = _escape_glob_literal(path.rstrip("/"))
    if glob is None:
        return (escaped_path, f"{escaped_path}/**")
    relative_glob = glob[3:] if glob.startswith("**/") else glob
    return (f"{escaped_path}/**/{relative_glob}",)


def _escape_glob_literal(value: str) -> str:
    return "".join(
        f"\\{character}" if character in "\\*?[]{{}}!" else character for character in value
    )


def _matching_excluded_directory(
    path: str,
    excluded_directories: tuple[str, ...],
) -> str | None:
    path_parts = tuple(part for part in path.strip("/").split("/") if part not in {"", "."})
    for directory in excluded_directories:
        directory_parts = tuple(directory.strip("/").split("/"))
        width = len(directory_parts)
        if any(
            path_parts[index : index + width] == directory_parts
            for index in range(len(path_parts) - width + 1)
        ):
            return directory
    return None


def _matching_protected_entry(
    path: str,
    protected_entry_names: tuple[str, ...],
) -> str | None:
    path_parts = tuple(part.casefold() for part in path.strip("/").split("/") if part)
    for entry in protected_entry_names:
        if entry.casefold() in path_parts:
            return entry
    return None


def _validate_balanced_glob_operators(value: str) -> None:
    stack: list[str] = []
    escaped = False
    pairs = {"]": "[", "}": "{"}
    for character in value:
        if escaped:
            escaped = False
            continue
        if character == "\\":
            escaped = True
        elif character in "[{":
            stack.append(character)
        elif character in pairs and (not stack or stack.pop() != pairs[character]):
            raise ValueError("Tool argument `glob` has unbalanced glob operators.")
    if escaped or stack:
        raise ValueError("Tool argument `glob` has unbalanced glob operators.")


def _validate_glob_character_ranges(value: str) -> None:
    cursor = 0
    escaped_outside_class = False
    while cursor < len(value):
        if escaped_outside_class:
            escaped_outside_class = False
            cursor += 1
            continue
        if value[cursor] == "\\":
            escaped_outside_class = True
            cursor += 1
            continue
        if value[cursor] != "[":
            cursor += 1
            continue
        end = cursor + 1
        escaped = False
        tokens: list[tuple[str, bool]] = []
        while end < len(value) and (value[end] != "]" or escaped):
            character = value[end]
            if escaped:
                tokens.append((character, True))
                escaped = False
            elif character == "\\":
                escaped = True
            else:
                tokens.append((character, False))
            end += 1
        first = 1 if tokens and tokens[0][0] in {"!", "^"} else 0
        if len(tokens) == first:
            raise ValueError("Tool argument `glob` has an empty character class.")
        for index in range(first + 1, len(tokens) - 1):
            character, was_escaped = tokens[index]
            if character != "-" or was_escaped:
                continue
            range_start = tokens[index - 1][0]
            range_end = tokens[index + 1][0]
            if ord(range_start) > ord(range_end):
                raise ValueError("Tool argument `glob` has an invalid character range.")
        cursor = end + 1


def _validate_no_nul(value: str, field_name: str) -> str:
    if "\0" in value:
        raise ValueError(f"Tool argument `{field_name}` must not contain NUL characters.")
    if len(value.encode("utf-8")) > MAX_SEARCH_ARGUMENT_BYTES:
        raise ValueError(
            f"Tool argument `{field_name}` must be at most {MAX_SEARCH_ARGUMENT_BYTES} bytes."
        )
    return value


# Match complete parser reasons, never project stderr fragments. Even the
# pattern display and parser-suggested snippets can contain caller secrets.
_REGEX_REASONS = {
    "repetition operator missing expression": (
        "missing_repetition_expression",
        "A repetition operator has no preceding expression. Escape literal braces "
        "or other regex metacharacters with a backslash.",
    ),
    "unclosed group": (
        "unclosed_group",
        "Close the group with `)` or escape a literal `(` with a backslash.",
    ),
    "unopened group": (
        "unopened_group",
        "Balance the parentheses or escape a literal `)` with a backslash.",
    ),
    "unclosed character class": (
        "unclosed_character_class",
        "Close the character class with `]` or escape a literal `[` with a backslash.",
    ),
    "unrecognized escape sequence": (
        "unrecognized_escape",
        "Use an escape supported by the regex syntax. To match a literal backslash, "
        "escape it with another backslash.",
    ),
    "invalid repetition count range, the start must be <= the end": (
        "invalid_repetition_range",
        "The repetition minimum must not exceed the maximum. Escape braces for literal text.",
    ),
}
_REGEX_DIAGNOSTIC_LIMIT = 16 * 1024
_REGEX_HEADERS = ("regex parse error:", "rg: regex parse error:")


def _regex_diagnostic(result: ExecResult, pattern: str) -> tuple[dict[str, Any], str]:
    """Recognize bounded rg diagnostics without echoing any backend text.

    Locations are zero-based UTF-8 byte offsets. Only printable ASCII, a
    verified display, and a caret span wholly inside the supplied pattern
    establish a location. Multiline/Unicode displays and wrapper locations
    deliberately return null rather than guessing display-column semantics.
    """
    diagnostic: dict[str, Any] = {
        "reason": "unavailable",
        "offset": None,
        "offset_unit": "utf8_byte",
    }
    fallback = "Parser detail unavailable. Escape regex metacharacters to search for literal text."
    if result.stderr_truncated or len(result.stderr) > _REGEX_DIAGNOSTIC_LIMIT:
        return diagnostic, fallback
    lines = result.stderr.splitlines()
    if not lines or lines[0] not in _REGEX_HEADERS:
        return diagnostic, fallback
    # Only an exact terminal reason is trusted. Future formats fall back safely.
    reason = (
        _REGEX_REASONS.get(lines[-1].removeprefix("error: "))
        if lines[-1].startswith("error: ")
        else None
    )
    if reason is None:
        return diagnostic, fallback
    diagnostic["reason"], explanation = reason
    if len(lines) == 4 and pattern and all(" " <= char <= "~" for char in pattern):
        display, marker = lines[1:3]
        prefix = None
        if display == "    " + pattern:
            prefix = 4
        elif display == "    (?:" + pattern + ")":
            prefix = 7
        if prefix is not None:
            caret_start = len(marker) - len(marker.lstrip(" "))
            carets = marker[caret_start:]
            start = caret_start - prefix
            if (
                carets
                and set(carets) == {"^"}
                and 0 <= start < len(pattern)
                and start + len(carets) <= len(pattern)
            ):
                diagnostic["offset"] = start
    if diagnostic["offset"] is None:
        explanation += " Pattern location unavailable."
    else:
        explanation += f" At pattern byte offset {diagnostic['offset']} (zero-based)."
    return diagnostic, explanation


def _search_failure_result(
    result: ExecResult,
    *,
    max_result_bytes: int,
    timeout_s: int,
    duration_ms: int,
    artifacts: list[dict[str, Any]],
    artifacts_truncated: bool,
    pattern: str | None = None,
) -> ToolResult:
    diagnostic = None
    if result.timed_out:
        error = "search_timed_out"
        message = f"Search timed out after {timeout_s} seconds."
    elif result.cancelled:
        error = "search_cancelled"
        message = "Search was cancelled."
    elif result.exit_code in {126, 127}:
        error = "search_unavailable"
        message = "Text search is unavailable because ripgrep could not be started."
    else:
        error = (
            "invalid_pattern"
            if result.exit_code == 2
            and pattern is not None
            and result.stderr.startswith(_REGEX_HEADERS)
            else "search_failed"
        )
        message = (
            "Search pattern is invalid." if error == "invalid_pattern" else "Text search failed."
        )
    if error == "invalid_pattern" and pattern is not None:
        diagnostic, explanation = _regex_diagnostic(result, pattern)
        message += " " + explanation
    content = _bounded_message(message, max_result_bytes)
    return ToolResult(
        content=content,
        structured={
            "error": error,
            "exit_code": result.exit_code,
            "stderr_bytes": (
                result.stderr_bytes
                if result.stderr_bytes is not None
                else len(result.stderr.encode("utf-8"))
            ),
            "duration_ms": duration_ms,
            **({"pattern_diagnostic": diagnostic} if diagnostic is not None else {}),
            **({"artifacts_truncated": True} if artifacts_truncated else {}),
        },
        artifacts=artifacts,
        is_error=True,
    )


def _elapsed_ms(started_at: float) -> int:
    return max(0, int((time.monotonic() - started_at) * 1000))


def _bounded_runner_diagnostic(
    diagnostic: dict[str, Any],
    *,
    max_bytes: int,
) -> tuple[dict[str, Any], bool]:
    sanitized = _omit_raw_stream_fields(diagnostic)
    if json_utf8_size_within_limit(sanitized, max_bytes):
        return sanitized, False
    return {"truncated": True}, True


def _bounded_runner_artifacts(
    artifacts: list[dict[str, Any]],
    *,
    max_bytes: int,
) -> tuple[list[dict[str, Any]], bool]:
    sanitized = _omit_raw_stream_fields(artifacts)
    if json_utf8_size_within_limit(sanitized, max_bytes):
        return sanitized, False
    return [{"type": "cayu.search_runner_artifacts.v1", "truncated": True}], True


def _omit_raw_stream_fields(value: Any) -> Any:
    if isinstance(value, list):
        return [_omit_raw_stream_fields(item) for item in value]
    if not isinstance(value, dict):
        return value
    sanitized: dict[str, Any] = {}
    omitted = False
    for key, item in value.items():
        if "stdout" in key.lower() or "stderr" in key.lower():
            omitted = True
            continue
        sanitized[key] = _omit_raw_stream_fields(item)
    if omitted:
        sanitized["raw_streams_omitted"] = True
    return sanitized


def _validate_exclude_directories(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise TypeError("exclude_directories must be an iterable of strings.")
    try:
        copied = tuple(values)
    except TypeError as exc:
        raise TypeError("exclude_directories must be an iterable of strings.") from exc
    validated: list[str] = []
    for value in copied:
        if type(value) is not str:
            raise TypeError("exclude_directories entries must be strings.")
        value = _validate_no_nul(
            require_unicode_scalar_text(
                require_nonblank(value, "exclude directory"),
                "exclude directory",
            ),
            "exclude directory",
        )
        normalized = posixpath.normpath(value)
        if posixpath.isabs(value) or normalized in {".", ".."} or normalized.startswith("../"):
            raise ValueError("exclude_directories entries must be relative directory paths.")
        if any(character in value for character in "*?[]{}!"):
            raise ValueError("exclude_directories entries must not contain glob operators.")
        validated.append(value.rstrip("/"))
    return tuple(validated)


def _validate_protected_entry_names(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str | bytes):
        raise TypeError("protected_entry_names must be an iterable of strings.")
    try:
        copied = tuple(values)
    except TypeError as exc:
        raise TypeError("protected_entry_names must be an iterable of strings.") from exc
    validated: list[str] = []
    seen: set[str] = set()
    for value in copied:
        if type(value) is not str:
            raise TypeError("protected_entry_names entries must be strings.")
        value = _validate_no_nul(
            require_unicode_scalar_text(
                require_nonblank(value, "protected entry name"),
                "protected entry name",
            ),
            "protected entry name",
        )
        if value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("protected_entry_names entries must be single path segments.")
        if any(character in value for character in "*?[]{}!"):
            raise ValueError("protected_entry_names entries must not contain glob operators.")
        key = value.casefold()
        if key in seen:
            raise ValueError("protected_entry_names entries must be unique.")
        seen.add(key)
        validated.append(value)
    return tuple(validated)
