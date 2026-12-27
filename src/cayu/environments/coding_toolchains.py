"""Backend-neutral admitted toolchain profiles for trusted-repository coding.

A :class:`CodingToolchainProfile` names what a coding agent may run: the exact
executables, the closed command authorities behind ``run_check`` and
``run_command``, the dependency inputs whose bytes the toolchain was built
from, and the probes that prove a sandbox matches. It says nothing about how a
sandbox is made, so the same profile can be verified by Docker
(``DockerCodingEnvironmentFactory``) or by a brokered sandbox
(``BrokeredSandboxCodingEnvironmentFactory``). ``DockerCodingToolchainProfile``
is its Docker subclass and adds the image, user and container restrictions.

``dependency_mode`` says where the dependencies come from. ``"image"`` (the
default) binds them to the image the profile was built with, and prohibits the
network. ``"repository_locks"`` installs them in the sandbox from the locks of
the repository it works on, with only the package registries reachable; see
:mod:`cayu.environments.repository_toolchains`.

This module imports nothing from Docker or the sandbox broker.
"""

from __future__ import annotations

import os
import re
import stat
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from cayu._command_diagnostics import CommandDenialCode, CommandValidationError
from cayu._validation import canonical_durable_json_bytes, require_durable_clean_nonblank
from cayu.environments._pyproject_environment import pyproject_environment_sha256
from cayu.environments.admission import (
    ExecutionAdmissionCandidate,
    ExecutionRequirements,
    evaluate_execution_admission,
)
from cayu.runners.base import ExecCommand, Runner
from cayu.tools.process_diagnostics import MAX_COMMAND_TIMEOUT_SECONDS
from cayu.workspaces.base import WorkspaceReadResult

CODING_TOOLCHAIN_PROFILE_SCHEMA = "cayu.coding_toolchain_profile.v1"
#: The command-authority schema is shared with Docker profiles and keeps its
#: original name, so selector fingerprints recorded in receipts don't change.
CODING_COMMAND_AUTHORITY_SCHEMA = "cayu.docker_coding_command_authority.v1"
MAX_CODING_PROFILE_COMMANDS = 128
MAX_CODING_PROFILE_DEPENDENCY_INPUTS = 64
MAX_CODING_PROFILE_PROBES = 32
MAX_CODING_DEPENDENCY_INPUT_BYTES = 16 * 1024 * 1024
MAX_STRUCTURED_COMMAND_ARGS = 64
MAX_STRUCTURED_COMMAND_ARG_BYTES = 4 * 1024
MAX_STRUCTURED_COMMAND_TOTAL_ARG_BYTES = 32 * 1024

_PROFILE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}\Z")
_SELECTOR = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")
_ENVIRONMENT_NAME = re.compile(r"[A-Z_][A-Z0-9_]{0,127}\Z")
_SHELL_CONTROL_CHARACTERS = frozenset("|&;<>()`$\n\r\0")
_MODEL_CONTROL_CHARACTERS = _SHELL_CONTROL_CHARACTERS | frozenset("*?{}~'\"")
_PROTECTED_PATH_PARTS = frozenset({".cayu", ".git", ".runtime"})
_CANDIDATE = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")
#: What a dependency input's digest covers; see :class:`CodingDependencyInput`.
CodingDependencyDigestScope = Literal["file", "pyproject_environment"]
# The stale-dependency message names at most this many inputs; longer or
# unprintable paths are only counted.
_MESSAGE_MAX_NAMED_PATHS = 5
_MESSAGE_MAX_PATH_CHARS = 200
#: Every image-bound coding profile prohibits these.
REQUIRED_PROHIBITED_CAPABILITIES = frozenset(
    {
        "docker_socket",
        "host_credentials",
        "host_git",
        "host_mounts",
        "network",
        "runtime_package_installation",
    }
)

#: What a ``dependency_mode="repository_locks"`` profile can't prohibit, because
#: its sandbox installs packages from the registries.
_REPOSITORY_LOCKS_CAPABILITIES = frozenset({"network", "runtime_package_installation"})
#: The only hosts such a sandbox may reach: PyPI, npm, and GitHub's npm registry
#: with the host it serves packages from.
PACKAGE_REGISTRY_HOSTS = (
    "files.pythonhosted.org",
    "npm.pkg.github.com",
    "pkg-npm.githubusercontent.com",
    "pypi.org",
    "registry.npmjs.org",
)
CodingDependencyMode = Literal["image", "repository_locks"]
#: The lock each package manager installs from, and the files beside it (in any
#: directory of the project) whose change asks for a new install.
_LOCK_NAMES: Mapping[str, str] = MappingProxyType({"uv": "uv.lock", "npm": "package-lock.json"})
_MANIFEST_NAMES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "uv": frozenset({"pyproject.toml", "setup.cfg", "setup.py", "uv.toml", ".python-version"}),
        "npm": frozenset({"package.json", ".npmrc"}),
    }
)


class CodingToolchainError(RuntimeError):
    """A typed safe failure at the toolchain profile boundary.

    ``paths`` stay on the exception. Published evidence carries only ``code``,
    ``path_count`` and ``paths_fingerprint``.
    """

    def __init__(self, code: str, message: str, *, paths: tuple[str, ...] = ()) -> None:
        self.code = require_durable_clean_nonblank(code, "code")
        self.paths = tuple(paths)
        super().__init__(require_durable_clean_nonblank(message, "message"))

    @property
    def path_count(self) -> int:
        """Return the number of affected private source paths."""

        return len(self.paths)

    @property
    def paths_fingerprint(self) -> str:
        """Return a stable identity without publishing repository paths."""

        return _fingerprint(
            {"paths": list(sorted(self.paths))},
            "toolchain_dependency_paths",
        )

    def diagnostic(self) -> dict[str, object]:
        """Return the bounded fields failure events may publish."""

        return {
            "code": self.code,
            "path_count": self.path_count,
            "paths_fingerprint": self.paths_fingerprint,
        }


class CodingDependencyInput(BaseModel):
    """One source input whose content determines toolchain freshness.

    ``digest_scope`` says what ``content_sha256`` covers. ``"file"`` (the
    default) is the exact bytes. ``"pyproject_environment"`` is only the parts
    of a ``pyproject.toml`` a ``uv sync`` installs from: ``[project]`` name,
    ``requires-python``, dependencies, optional dependencies and ``dynamic``,
    plus ``[build-system]``, ``[dependency-groups]`` and ``[tool.uv]``. Use it
    when the toolchain reads the file only to install the environment, so a
    tool setting such as a pytest marker doesn't make the toolchain stale.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    path: str = Field(max_length=4096)
    content_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    max_bytes: StrictInt = Field(
        default=MAX_CODING_DEPENDENCY_INPUT_BYTES,
        ge=1,
        le=MAX_CODING_DEPENDENCY_INPUT_BYTES,
    )
    # Left out of dumps at its default, so profiles recorded before the field
    # existed keep their fingerprints.
    digest_scope: CodingDependencyDigestScope = Field(
        default="file",
        exclude_if=lambda value: value == "file",
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _workspace_relative_path(value, field_name="path", allow_root=False)

    @model_validator(mode="after")
    def validate_digest_scope(self) -> CodingDependencyInput:
        if (
            self.digest_scope == "pyproject_environment"
            and PurePosixPath(self.path).name != "pyproject.toml"
        ):
            raise ValueError("The pyproject_environment digest scope needs a pyproject.toml path.")
        return self

    @classmethod
    def from_content(
        cls,
        path: str,
        content: bytes,
        *,
        digest_scope: CodingDependencyDigestScope = "file",
        max_bytes: int = MAX_CODING_DEPENDENCY_INPUT_BYTES,
    ) -> CodingDependencyInput:
        """Record ``content`` as it is now, under ``digest_scope``.

        Raises ``ValueError`` when a ``pyproject_environment`` input is not
        valid TOML.
        """

        if type(content) is not bytes:
            raise TypeError("content must be bytes.")
        if len(content) > max_bytes:
            raise ValueError(f"Dependency input {path!r} exceeds its {max_bytes}-byte limit.")
        if digest_scope == "pyproject_environment":
            digest = pyproject_environment_sha256(content)
        else:
            digest = "sha256:" + sha256(content).hexdigest()
        return cls(path=path, content_sha256=digest, max_bytes=max_bytes, digest_scope=digest_scope)

    def matches(self, content: bytes) -> bool:
        """Whether ``content`` still has the recorded digest under this input's scope."""

        if self.digest_scope == "file":
            return "sha256:" + sha256(content).hexdigest() == self.content_sha256
        try:
            return pyproject_environment_sha256(content) == self.content_sha256
        except ValueError:
            return False


class CodingFixedEnvironmentVariable(BaseModel):
    """One non-secret implementation-owned environment value."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(max_length=128)
    value: str = Field(max_length=4096)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        name = require_durable_clean_nonblank(value, "name")
        if _ENVIRONMENT_NAME.fullmatch(name) is None:
            raise ValueError("Environment names must use uppercase portable identifiers.")
        return name

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: str) -> str:
        if type(value) is not str or any(character in value for character in "\0\r\n"):
            raise ValueError("Environment values must be single-line Unicode strings.")
        value.encode("utf-8")
        return value


class CodingAdmissionProbe(BaseModel):
    """One bounded implementation-owned probe against the exact final sandbox."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    probe_id: str = Field(max_length=128)
    argv: tuple[str, ...] = Field(min_length=1, max_length=32)
    expected_exit_codes: tuple[StrictInt, ...] = (0,)
    stdout_sha256: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    timeout_seconds: StrictInt = Field(default=10, ge=1, le=60)
    max_output_bytes: StrictInt = Field(default=16 * 1024, ge=1, le=64 * 1024)

    @field_validator("probe_id")
    @classmethod
    def validate_probe_id(cls, value: str) -> str:
        probe_id = require_durable_clean_nonblank(value, "probe_id")
        if _SELECTOR.fullmatch(probe_id) is None:
            raise ValueError("probe_id must be a portable lowercase identifier.")
        return probe_id

    @field_validator("argv")
    @classmethod
    def validate_argv(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validated_owned_argv(value, field_name="argv")

    @field_validator("expected_exit_codes")
    @classmethod
    def validate_expected_exit_codes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or len(value) > 16:
            raise ValueError("expected_exit_codes must contain between 1 and 16 entries.")
        if any(type(item) is not int or item < 0 or item > 255 for item in value):
            raise ValueError("expected_exit_codes entries must be integers from 0 through 255.")
        if tuple(sorted(set(value))) != value:
            raise ValueError("expected_exit_codes must be unique and sorted.")
        return value


class CodingDependencyScript(BaseModel):
    """One package.json script as admitted."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(min_length=1, max_length=256)
    command_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @classmethod
    def from_command(cls, name: str, command: str) -> CodingDependencyScript:
        return cls(
            name=name, command_sha256="sha256:" + sha256(command.encode("utf-8")).hexdigest()
        )


class CodingDependencyPackage(BaseModel):
    """A package.json of an npm project and its scripts, which a check must find unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    path: str = Field(max_length=4096)
    content_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    scripts: tuple[CodingDependencyScript, ...] = Field(default=(), max_length=1024)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _workspace_relative_path(value, field_name="path", allow_root=False)


class CodingDependencyProject(BaseModel):
    """One project of a repository whose locked dependencies the sandbox installs.

    The install command is fixed by these fields; neither the repository nor a
    model writes one. ``uv`` installs with ``uv sync --locked``, which fails when
    ``pyproject.toml`` and ``uv.lock`` disagree. ``npm`` installs with
    ``npm ci --ignore-scripts``: a package's install scripts could write into
    the repository or fetch from hosts the sandbox can't reach.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    path: str = Field(default=".", max_length=4096)
    manager: Literal["uv", "npm"]
    executable: str = Field(max_length=4096)
    #: ``uv`` only: the extras and dependency groups to install, and whether the
    #: project is a workspace whose members are installed too.
    extras: tuple[str, ...] = Field(default=(), max_length=16)
    groups: tuple[str, ...] = Field(default=(), max_length=16)
    all_packages: StrictBool = False
    #: ``npm`` only: its package.json and its members', and every .npmrc. They
    #: decide what ``npm run`` runs.
    packages: tuple[CodingDependencyPackage, ...] = Field(default=(), max_length=4096)
    npmrcs: tuple[CodingDependencyInput, ...] = Field(default=(), max_length=64)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return _workspace_relative_path(value, field_name="path", allow_root=True)

    @field_validator("executable")
    @classmethod
    def validate_executable(cls, value: str) -> str:
        return CodingCommandAuthority.validate_executable(value)

    @field_validator("extras", "groups")
    @classmethod
    def validate_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if tuple(sorted(set(value))) != value or any(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", item) is None for item in value
        ):
            raise ValueError("extras and groups must be unique, sorted and portable names.")
        return value

    @model_validator(mode="after")
    def validate_manager_fields(self) -> CodingDependencyProject:
        if self.manager == "npm" and (self.extras or self.groups or self.all_packages):
            raise ValueError("extras, groups and all_packages apply to uv projects only.")
        if self.manager == "uv" and (self.packages or self.npmrcs):
            raise ValueError("packages and npmrcs apply to npm projects only.")
        if self.manager == "npm" and self.file("package.json") not in {
            item.path for item in self.packages
        }:
            raise ValueError("An npm project names its own package.json in packages.")
        return self

    def file(self, name: str) -> str:
        return name if self.path == "." else f"{self.path}/{name}"

    @property
    def lock_path(self) -> str:
        return self.file(_LOCK_NAMES[self.manager])

    def contains(self, path: str) -> bool:
        return self.path == "." or path.startswith(self.path + "/")

    def is_input(self, path: str) -> bool:
        """Whether a change to ``path`` asks for a new install of this project."""

        if path == self.lock_path:
            return True
        parsed = PurePosixPath(path)
        return parsed.name in _MANIFEST_NAMES[self.manager] and self.contains(path)

    @property
    def install_argv(self) -> tuple[str, ...]:
        if self.manager == "npm":
            return (
                self.executable,
                "--prefix",
                self.path,
                "ci",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
            )
        return (
            self.executable,
            "--directory",
            self.path,
            "sync",
            "--locked",
            "--no-progress",
            # Not linked to uv's cache, where an edit would survive the next install.
            *("--link-mode", "copy"),
            *(("--all-packages",) if self.all_packages else ()),
            *(argument for extra in self.extras for argument in ("--extra", extra)),
            *(argument for group in self.groups for argument in ("--group", group)),
        )


class CodingCommandAuthority(BaseModel):
    """Closed application-owned authority for one named check or structured command."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal["cayu.docker_coding_command_authority.v1"] = Field(
        default=CODING_COMMAND_AUTHORITY_SCHEMA,
        alias="schema",
    )
    selector: str = Field(max_length=128)
    revision: str = Field(max_length=128)
    description: str = Field(max_length=4096)
    exposure: Literal["named_check", "structured_command"]
    executable: str = Field(max_length=4096)
    fixed_arguments: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    suffix_arguments: tuple[str, ...] = Field(default_factory=tuple, max_length=16)
    allowed_flags: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    required_flags: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    flags_with_values: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    path_value_flags: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    allowed_literals: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    allow_positional_arguments: StrictBool = False
    positional_arguments_are_paths: StrictBool = False
    positional_path_prefixes: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    positional_path_suffixes: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    allow_pytest_node_ids: StrictBool = False
    min_arguments: StrictInt = Field(default=0, ge=0, le=MAX_STRUCTURED_COMMAND_ARGS)
    max_arguments: StrictInt = Field(default=16, ge=0, le=MAX_STRUCTURED_COMMAND_ARGS)
    max_argument_bytes: StrictInt = Field(
        default=1024,
        ge=1,
        le=MAX_STRUCTURED_COMMAND_ARG_BYTES,
    )
    max_total_argument_bytes: StrictInt = Field(
        default=8 * 1024,
        ge=1,
        le=MAX_STRUCTURED_COMMAND_TOTAL_ARG_BYTES,
    )
    default_working_directory: str = "."
    allowed_working_directories: tuple[str, ...] = (".",)
    fixed_environment: tuple[CodingFixedEnvironmentVariable, ...] = ()
    timeout_seconds: StrictInt = Field(default=60, ge=1, le=MAX_COMMAND_TIMEOUT_SECONDS)
    max_output_bytes: StrictInt = Field(default=50_000, ge=1, le=200_000)
    max_model_output_bytes: StrictInt = Field(default=16_000, ge=256, le=50_000)
    allowed_exit_codes: tuple[StrictInt, ...] = (0,)
    effect: Literal["read_only", "workspace_mutating"] = "read_only"
    parallel_safe: StrictBool = False
    idempotent: StrictBool = False
    mutation_path_prefixes: tuple[str, ...] = ()
    dependency_sensitive: StrictBool = True
    approval: Literal["ordinary", "required"] = "ordinary"
    approval_expires_in_seconds: StrictInt | None = Field(
        default=None,
        ge=1,
        le=86_400,
    )

    @field_validator("selector")
    @classmethod
    def validate_selector(cls, value: str) -> str:
        selector = require_durable_clean_nonblank(value, "selector")
        if _SELECTOR.fullmatch(selector) is None:
            raise ValueError("selector must be a portable lowercase identifier.")
        return selector

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, value: str) -> str:
        revision = require_durable_clean_nonblank(value, "revision")
        if _REVISION.fullmatch(revision) is None:
            raise ValueError("revision must be a portable version identifier.")
        return revision

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        return require_durable_clean_nonblank(value, "description")

    @field_validator("executable")
    @classmethod
    def validate_executable(cls, value: str) -> str:
        executable = require_durable_clean_nonblank(value, "executable")
        if not executable.startswith("/") or any(
            character.isspace() or character in _SHELL_CONTROL_CHARACTERS
            for character in executable
        ):
            raise ValueError("Command-authority executables must be exact absolute guest paths.")
        parsed = PurePosixPath(executable)
        if ".." in parsed.parts or str(parsed) != executable:
            raise ValueError("Command-authority executable paths must be normalized.")
        return executable

    @field_validator("fixed_arguments", "suffix_arguments")
    @classmethod
    def validate_owned_arguments(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        return _validated_owned_argv(value, field_name=info.field_name, allow_empty=True)

    @field_validator(
        "allowed_flags",
        "required_flags",
        "flags_with_values",
        "path_value_flags",
    )
    @classmethod
    def validate_flags(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        if tuple(sorted(set(value))) != value:
            raise ValueError(f"{info.field_name} must be unique and sorted.")
        for flag in value:
            if (
                type(flag) is not str
                or not flag.startswith("-")
                or flag in {"-", "--"}
                or "=" in flag
                or any(character.isspace() for character in flag)
                or any(character in flag for character in _SHELL_CONTROL_CHARACTERS)
            ):
                raise ValueError(f"{info.field_name} entries must be exact portable flags.")
        return value

    @field_validator("allowed_literals")
    @classmethod
    def validate_literals(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if tuple(sorted(set(value))) != value:
            raise ValueError("allowed_literals must be unique and sorted.")
        return _validated_owned_argv(value, field_name="allowed_literals", allow_empty=True)

    @field_validator("positional_path_prefixes", "mutation_path_prefixes")
    @classmethod
    def validate_path_prefixes(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        owned = tuple(
            _workspace_relative_path(item, field_name=info.field_name, allow_root=False)
            for item in value
        )
        if tuple(sorted(set(owned))) != owned:
            raise ValueError(f"{info.field_name} must be unique and sorted.")
        return owned

    @field_validator("positional_path_suffixes")
    @classmethod
    def validate_path_suffixes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if tuple(sorted(set(value))) != value:
            raise ValueError("positional_path_suffixes must be unique and sorted.")
        if any(
            type(item) is not str
            or not item.startswith(".")
            or "/" in item
            or "\\" in item
            or any(character in item for character in _SHELL_CONTROL_CHARACTERS)
            for item in value
        ):
            raise ValueError("positional_path_suffixes entries must be portable suffixes.")
        return value

    @field_validator("default_working_directory")
    @classmethod
    def validate_default_working_directory(cls, value: str) -> str:
        return _workspace_relative_path(
            value,
            field_name="default_working_directory",
            allow_root=True,
        )

    @field_validator("allowed_working_directories")
    @classmethod
    def validate_allowed_working_directories(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("allowed_working_directories must not be empty.")
        owned = tuple(
            _workspace_relative_path(
                item,
                field_name="allowed_working_directories",
                allow_root=True,
            )
            for item in value
        )
        if tuple(sorted(set(owned))) != owned:
            raise ValueError("allowed_working_directories must be unique and sorted.")
        return owned

    @field_validator("fixed_environment")
    @classmethod
    def validate_fixed_environment(
        cls,
        value: tuple[CodingFixedEnvironmentVariable, ...],
    ) -> tuple[CodingFixedEnvironmentVariable, ...]:
        names = [item.name for item in value]
        if {
            "HOME",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "XDG_STATE_HOME",
        }.intersection(names):
            raise ValueError("fixed_environment cannot replace Runtime-owned home/XDG directories.")
        if names != sorted(names) or len(names) != len(set(names)):
            raise ValueError("fixed_environment must be unique and sorted by name.")
        return value

    @field_validator("allowed_exit_codes")
    @classmethod
    def validate_allowed_exit_codes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or len(value) > 16:
            raise ValueError("allowed_exit_codes must contain between 1 and 16 entries.")
        if any(type(item) is not int or item < 0 or item > 255 for item in value):
            raise ValueError("allowed_exit_codes entries must be integers from 0 through 255.")
        if tuple(sorted(set(value))) != value:
            raise ValueError("allowed_exit_codes must be unique and sorted.")
        return value

    @model_validator(mode="after")
    def validate_relationships(self) -> CodingCommandAuthority:
        if not set(self.flags_with_values).issubset(self.allowed_flags):
            raise ValueError("flags_with_values must be a subset of allowed_flags.")
        if not set(self.required_flags).issubset(self.allowed_flags):
            raise ValueError("required_flags must be a subset of allowed_flags.")
        if not set(self.path_value_flags).issubset(self.flags_with_values):
            raise ValueError("path_value_flags must be a subset of flags_with_values.")
        if self.exposure == "named_check" and (
            self.allowed_flags
            or self.allowed_literals
            or self.allow_positional_arguments
            or self.max_arguments != 0
        ):
            raise ValueError("Named-check authorities cannot accept model arguments.")
        if self.positional_arguments_are_paths and not self.allow_positional_arguments:
            raise ValueError("positional_arguments_are_paths requires allow_positional_arguments.")
        if self.positional_path_prefixes and not self.positional_arguments_are_paths:
            raise ValueError("positional_path_prefixes require positional path arguments.")
        if self.positional_path_suffixes and not self.positional_arguments_are_paths:
            raise ValueError("positional_path_suffixes require positional path arguments.")
        if self.allow_pytest_node_ids and not self.positional_arguments_are_paths:
            raise ValueError("allow_pytest_node_ids requires positional path arguments.")
        if self.default_working_directory not in self.allowed_working_directories:
            raise ValueError(
                "default_working_directory must be one of allowed_working_directories."
            )
        if self.min_arguments > self.max_arguments:
            raise ValueError("min_arguments cannot exceed max_arguments.")
        if self.effect == "read_only" and self.mutation_path_prefixes:
            raise ValueError("Read-only command authorities cannot declare mutation paths.")
        if self.effect == "workspace_mutating" and not self.mutation_path_prefixes:
            raise ValueError("Mutating command authorities require bounded mutation paths.")
        if self.effect == "workspace_mutating" and self.parallel_safe:
            raise ValueError("Workspace-mutating command authorities cannot be parallel-safe.")
        if self.approval == "ordinary" and self.approval_expires_in_seconds is not None:
            raise ValueError("Only approval-required authorities can declare approval expiry.")
        return self

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self.model_dump(mode="json", by_alias=True), "command_authority")

    @property
    def environment(self) -> dict[str, str] | None:
        if not self.fixed_environment:
            return None
        return {item.name: item.value for item in self.fixed_environment}

    def command_argv(self, arguments: tuple[str, ...] = ()) -> tuple[str, ...]:
        validated = self.validate_model_arguments(arguments)
        return (self.executable, *self.fixed_arguments, *validated, *self.suffix_arguments)

    def validate_model_arguments(self, arguments: tuple[str, ...]) -> tuple[str, ...]:
        if type(arguments) is not tuple or any(type(item) is not str for item in arguments):
            raise ValueError("Structured command arguments must be a tuple of strings.")
        if len(arguments) > self.max_arguments:
            raise ValueError(f"Structured command accepts at most {self.max_arguments} arguments.")
        if len(arguments) < self.min_arguments:
            raise ValueError(
                f"Structured command requires at least {self.min_arguments} arguments."
            )
        total = 0
        expect_value_for: str | None = None
        seen_flags: set[str] = set()
        for argument in arguments:
            try:
                encoded = argument.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError(
                    "Structured command arguments must contain Unicode scalars."
                ) from None
            if not argument or len(encoded) > self.max_argument_bytes:
                raise ValueError("Structured command argument is empty or exceeds its byte limit.")
            total += len(encoded)
            if total > self.max_total_argument_bytes:
                raise ValueError("Structured command arguments exceed their aggregate byte limit.")
            if any(character in argument for character in _MODEL_CONTROL_CHARACTERS):
                raise ValueError(
                    "Structured command arguments cannot contain shell or expansion syntax."
                )
            if argument.startswith("@"):
                raise ValueError("Structured command response-file indirection is not allowed.")
            if expect_value_for is not None:
                if argument.startswith("-"):
                    raise ValueError(
                        f"Structured command flag {expect_value_for!r} requires a value."
                    )
                if expect_value_for in self.path_value_flags:
                    _validate_model_path_argument(argument, authority=self)
                expect_value_for = None
                continue
            if argument.startswith("-"):
                flag, separator, attached = argument.partition("=")
                if flag not in self.allowed_flags:
                    raise ValueError("Structured command argument contains an undeclared flag.")
                if flag in seen_flags:
                    raise ValueError("Structured command flag cannot be repeated.")
                seen_flags.add(flag)
                if flag in self.flags_with_values:
                    if separator:
                        if not attached:
                            raise ValueError("Structured command flag requires a nonempty value.")
                        if flag in self.path_value_flags:
                            _validate_model_path_argument(attached, authority=self)
                    else:
                        expect_value_for = flag
                elif separator:
                    raise ValueError("Structured command flag does not accept an attached value.")
                continue
            if argument in self.allowed_literals:
                continue
            if self.allowed_literals:
                raise ValueError("Structured command argument contains an undeclared literal.")
            if not self.allow_positional_arguments:
                raise ValueError(
                    "Structured command selector does not accept positional arguments."
                )
            if self.positional_arguments_are_paths:
                _validate_model_path_argument(argument, authority=self)
        if expect_value_for is not None:
            raise ValueError(f"Structured command flag {expect_value_for!r} requires a value.")
        missing_flags = set(self.required_flags) - seen_flags
        if missing_flags:
            raise ValueError("Structured command request omits a required flag.")
        return tuple(arguments)

    def validate_working_directory(self, value: str | None) -> str:
        candidate = self.default_working_directory if value is None else value
        candidate = _workspace_relative_path(
            candidate,
            field_name="working_directory",
            allow_root=True,
        )
        if candidate not in self.allowed_working_directories:
            raise ValueError("Structured command working directory is not admitted.")
        return candidate


class CodingToolchainProfile(BaseModel):
    """Versioned reconstructable authority for one coding toolchain on any backend.

    An ``"image"`` profile (the default ``dependency_mode``) prohibits
    ``network``: a backend verifies it only in a sandbox with no outbound
    network. A ``"repository_locks"`` profile instead names the package
    registries its sandbox may reach (``registry_hosts``, from
    ``PACKAGE_REGISTRY_HOSTS`` only) and the projects whose locks are installed
    there; its ``dependency_inputs`` are the locks as admitted. Tools and factories accept this exact
    class or exactly ``DockerCodingToolchainProfile``, never another subclass,
    and keep a Cayu-validated copy (see :func:`owned_coding_toolchain_profile`).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal["cayu.coding_toolchain_profile.v1"] = Field(
        default=CODING_TOOLCHAIN_PROFILE_SCHEMA,
        alias="schema",
    )
    profile_id: str = Field(max_length=128)
    revision: str = Field(max_length=128)
    platform_os: Literal["linux"] = "linux"
    #: ``None`` leaves the architecture to the backend; a Docker profile pins it.
    platform_architecture: Literal["amd64", "arm64"] | None = None
    working_directory: str = "/workspace"
    workspace_path: str = "/workspace"
    read_only_support_paths: tuple[str, ...] = ()
    command_authorities: tuple[CodingCommandAuthority, ...] = Field(
        default_factory=tuple,
        max_length=MAX_CODING_PROFILE_COMMANDS,
    )
    dependency_inputs: tuple[CodingDependencyInput, ...] = Field(
        default_factory=tuple,
        max_length=MAX_CODING_PROFILE_DEPENDENCY_INPUTS,
    )
    trusted_build_context_sha256: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )
    application_dependency_identity: str | None = Field(default=None, max_length=256)
    # These four are left out of dumps at their defaults, so an image profile
    # keeps the form and fingerprint it always had.
    dependency_mode: CodingDependencyMode = Field(
        default="image", exclude_if=lambda value: value == "image"
    )
    registry_hosts: tuple[str, ...] = Field(default=(), exclude_if=lambda value: not value)
    dependency_projects: tuple[CodingDependencyProject, ...] = Field(
        default=(), max_length=32, exclude_if=lambda value: not value
    )
    #: Manifests and locks nothing can parse in the admitted commit, such as ones
    #: with merge conflict markers. A session then starts with nothing installed, and
    #: no check or dependency-sensitive command runs until each can be parsed and
    #: every project is installed.
    unreadable_dependency_paths: tuple[str, ...] = Field(
        default=(), max_length=256, exclude_if=lambda value: not value
    )
    #: The command a stale-dependency error tells the operator to run, for
    #: example ``uv run --no-sync python build_coding_image.py``. It is guidance,
    #: not authority: it is left out of the fingerprint.
    rebuild_command: str | None = Field(
        default=None,
        max_length=256,
        exclude_if=lambda value: value is None,
    )
    admission_probes: tuple[CodingAdmissionProbe, ...] = Field(
        default_factory=tuple,
        max_length=MAX_CODING_PROFILE_PROBES,
    )
    prohibited_capabilities: tuple[str, ...] = tuple(sorted(REQUIRED_PROHIBITED_CAPABILITIES))
    result_publication_max_bytes: StrictInt = Field(default=50_000, ge=256, le=200_000)
    redaction_behavior_version: str = "1"
    adoption_behavior_version: str = "1"

    @field_validator("profile_id")
    @classmethod
    def validate_profile_id(cls, value: str) -> str:
        profile_id = require_durable_clean_nonblank(value, "profile_id")
        if _PROFILE_ID.fullmatch(profile_id) is None:
            raise ValueError("profile_id must be a portable identifier.")
        return profile_id

    @field_validator("revision", "redaction_behavior_version", "adoption_behavior_version")
    @classmethod
    def validate_version(cls, value: str, info) -> str:
        version = require_durable_clean_nonblank(value, info.field_name)
        if _REVISION.fullmatch(version) is None:
            raise ValueError(f"{info.field_name} must be a portable version identifier.")
        return version

    @field_validator("application_dependency_identity")
    @classmethod
    def validate_application_dependency_identity(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, "application_dependency_identity")

    @field_validator("working_directory", "workspace_path")
    @classmethod
    def validate_absolute_workspace_path(cls, value: str, info) -> str:
        path = require_durable_clean_nonblank(value, info.field_name)
        parsed = PurePosixPath(path)
        if not parsed.is_absolute() or str(parsed) != path or ".." in parsed.parts:
            raise ValueError(f"{info.field_name} must be a normalized absolute guest path.")
        return path

    @field_validator("read_only_support_paths")
    @classmethod
    def validate_read_only_support_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        owned: list[str] = []
        for item in value:
            path = require_durable_clean_nonblank(item, "read_only_support_paths item")
            parsed = PurePosixPath(path)
            if not parsed.is_absolute() or str(parsed) != path or ".." in parsed.parts:
                raise ValueError(
                    "read_only_support_paths entries must be normalized absolute paths."
                )
            owned.append(path)
        if tuple(sorted(set(owned))) != tuple(owned):
            raise ValueError("read_only_support_paths must be unique and sorted.")
        return tuple(owned)

    @field_validator("command_authorities")
    @classmethod
    def validate_command_authorities(
        cls,
        value: tuple[CodingCommandAuthority, ...],
    ) -> tuple[CodingCommandAuthority, ...]:
        _require_unique_sorted(
            [item.selector for item in value],
            field_name="command_authorities",
            key_name="selector",
        )
        return value

    @field_validator("dependency_inputs")
    @classmethod
    def validate_dependency_inputs(
        cls,
        value: tuple[CodingDependencyInput, ...],
    ) -> tuple[CodingDependencyInput, ...]:
        _require_unique_sorted(
            [item.path for item in value],
            field_name="dependency_inputs",
            key_name="path",
        )
        return value

    @field_validator("unreadable_dependency_paths")
    @classmethod
    def validate_unreadable_dependency_paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        owned = tuple(
            _workspace_relative_path(
                item, field_name="unreadable_dependency_paths", allow_root=False
            )
            for item in value
        )
        if tuple(sorted(set(owned))) != owned:
            raise ValueError("unreadable_dependency_paths must be unique and sorted.")
        return owned

    @field_validator("admission_probes")
    @classmethod
    def validate_admission_probes(
        cls,
        value: tuple[CodingAdmissionProbe, ...],
    ) -> tuple[CodingAdmissionProbe, ...]:
        _require_unique_sorted(
            [item.probe_id for item in value],
            field_name="admission_probes",
            key_name="probe_id",
        )
        return value

    @field_validator("prohibited_capabilities")
    @classmethod
    def validate_prohibited_capabilities(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        owned = tuple(
            require_durable_clean_nonblank(item, "prohibited_capability") for item in value
        )
        if tuple(sorted(set(owned))) != owned:
            raise ValueError("prohibited_capabilities must be unique and sorted.")
        required = REQUIRED_PROHIBITED_CAPABILITIES
        if info.data.get("dependency_mode") == "repository_locks":
            required = required - _REPOSITORY_LOCKS_CAPABILITIES
            if _REPOSITORY_LOCKS_CAPABILITIES.intersection(owned):
                raise ValueError(
                    "A repository_locks profile installs packages from the registries, so it "
                    "cannot claim to prohibit network or runtime_package_installation."
                )
        missing = sorted(required - set(owned))
        if missing:
            kind = "Coding toolchain" if cls is CodingToolchainProfile else "Docker coding"
            raise ValueError(
                f"{kind} profiles cannot omit prohibited capabilities: " + ", ".join(missing)
            )
        return owned

    @model_validator(mode="after")
    def validate_profile_relationships(self) -> CodingToolchainProfile:
        self._validate_shared_relationships()
        return self

    def _validate_dependency_mode(self) -> None:
        if self.dependency_mode == "image":
            if self.registry_hosts or self.dependency_projects or self.unreadable_dependency_paths:
                raise ValueError(
                    "registry_hosts, dependency_projects and unreadable_dependency_paths need "
                    "dependency_mode='repository_locks'."
                )
            return
        if type(self) is not CodingToolchainProfile:
            raise ValueError(
                "The docker coding backend can't limit a container to the package registries, "
                "so it doesn't run dependency_mode='repository_locks'; use the cayu-cloud backend."
            )
        if not self.registry_hosts or tuple(sorted(set(self.registry_hosts))) != (
            self.registry_hosts
        ):
            raise ValueError("registry_hosts must be nonempty, unique and sorted.")
        unknown = sorted(set(self.registry_hosts) - set(PACKAGE_REGISTRY_HOSTS))
        if unknown:
            raise ValueError(
                "registry_hosts may name package registries only, not: " + ", ".join(unknown)
            )
        if self.trusted_build_context_sha256 is not None:
            raise ValueError(
                "A repository_locks profile runs on a generic image and binds no build context."
            )
        if any(not item.dependency_sensitive for item in self.named_check_authorities):
            raise ValueError(
                "A repository_locks profile's named checks must be dependency_sensitive, so "
                "each records what was installed when it ran."
            )
        projects = [(item.path, item.manager) for item in self.dependency_projects]
        if projects != sorted(set(projects)):
            raise ValueError("dependency_projects must be unique and sorted by path and manager.")

    def _validate_shared_relationships(self) -> None:
        self._validate_dependency_mode()
        if self.working_directory != self.workspace_path:
            raise ValueError("The first profile version requires workdir to equal workspace_path.")
        if any(
            path == self.workspace_path or path.startswith(self.workspace_path + "/")
            for path in self.read_only_support_paths
        ):
            raise ValueError("Read-only support paths must stay outside the writable workspace.")
        executable_paths = {authority.executable for authority in self.command_authorities} | {
            project.executable for project in self.dependency_projects
        }
        if any(
            authority.max_model_output_bytes * 2 > self.result_publication_max_bytes
            for authority in self.command_authorities
        ):
            raise ValueError(
                "Command model-output bounds must fit the profile publication ceiling."
            )
        for probe in self.admission_probes:
            if probe.argv[0] not in executable_paths:
                raise ValueError(
                    "Admission probes must use a declared executable authority: probe "
                    f"{probe.probe_id!r} runs {probe.argv[0]!r}, which no command "
                    "authority declares."
                )

    @field_validator("rebuild_command")
    @classmethod
    def validate_rebuild_command(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = require_durable_clean_nonblank(value, "rebuild_command")
        if not value.isprintable() or "`" in value:
            raise ValueError("rebuild_command must be one printable line without backticks.")
        return value

    @property
    def fingerprint(self) -> str:
        return _fingerprint(
            self.model_dump(mode="json", by_alias=True, exclude={"rebuild_command"}),
            "toolchain_profile",
        )

    @property
    def dependency_identity(self) -> str:
        return _fingerprint(
            {
                "dependency_inputs": [
                    item.model_dump(mode="json") for item in self.dependency_inputs
                ],
                "trusted_build_context_sha256": self.trusted_build_context_sha256,
                "application_dependency_identity": self.application_dependency_identity,
            },
            "toolchain_dependencies",
        )

    @property
    def required_executables(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {item.executable for item in self.command_authorities}
                | {item.executable for item in self.dependency_projects}
            )
        )

    @property
    def named_check_authorities(self) -> tuple[CodingCommandAuthority, ...]:
        return tuple(item for item in self.command_authorities if item.exposure == "named_check")

    @property
    def structured_command_authorities(self) -> tuple[CodingCommandAuthority, ...]:
        return tuple(
            item for item in self.command_authorities if item.exposure == "structured_command"
        )

    def command_authority(
        self,
        selector: str,
        *,
        exposure: Literal["named_check", "structured_command"] | None = None,
    ) -> CodingCommandAuthority | None:
        return next(
            (
                item
                for item in self.command_authorities
                if item.selector == selector and (exposure is None or item.exposure == exposure)
            ),
            None,
        )

    def evidence(self) -> dict[str, object]:
        """Return the bounded non-secret identity included in runtime receipts."""

        evidence: dict[str, object] = {
            "toolchain_profile_id": self.profile_id,
            "toolchain_profile_revision": self.revision,
            "toolchain_profile_fingerprint": self.fingerprint,
            "toolchain_working_directory": self.working_directory,
            "toolchain_prohibited_capabilities": list(self.prohibited_capabilities),
            "toolchain_dependency_identity": self.dependency_identity,
            "toolchain_result_publication_max_bytes": self.result_publication_max_bytes,
            "toolchain_redaction_behavior_version": self.redaction_behavior_version,
            "toolchain_adoption_behavior_version": self.adoption_behavior_version,
        }
        if self.platform_architecture is not None:
            evidence["toolchain_platform"] = f"{self.platform_os}/{self.platform_architecture}"
        if self.dependency_mode != "image":
            evidence["toolchain_dependency_mode"] = self.dependency_mode
            evidence["toolchain_registry_hosts"] = list(self.registry_hosts)
        return evidence


def owned_coding_toolchain_profile(value: object) -> CodingToolchainProfile:
    """Return a Cayu-validated copy of an exact coding or Docker toolchain profile.

    Only ``CodingToolchainProfile`` and ``DockerCodingToolchainProfile``
    themselves are accepted. A subclass could override validation, argv
    construction or the fingerprint and so widen what a model may run, and
    re-validating it into a base class would silently drop its own fields. The
    copy is re-validated into the same exact class, so its fingerprint can be
    rebuilt from serialized data on recovery.
    """

    from cayu.environments.docker_toolchains import DockerCodingToolchainProfile

    profile_type = type(value)
    if profile_type is not CodingToolchainProfile and profile_type is not (
        DockerCodingToolchainProfile
    ):
        raise TypeError(
            "toolchain_profile must be an exact CodingToolchainProfile or "
            "DockerCodingToolchainProfile."
        )
    assert isinstance(value, CodingToolchainProfile)
    return profile_type.model_validate(value.model_dump(mode="python", by_alias=True))


def _toolchain_error_type(profile: CodingToolchainProfile) -> type[CodingToolchainError]:
    """Docker profiles keep raising ``DockerCodingToolchainError`` for existing handlers."""

    from cayu.environments.docker_toolchains import (
        DockerCodingToolchainError,
        DockerCodingToolchainProfile,
    )

    if type(profile) is DockerCodingToolchainProfile:
        return DockerCodingToolchainError
    return CodingToolchainError


@dataclass(frozen=True)
class CodingToolchainEvidencePolicy:
    """The evidence a runner of one admission candidate must show for a neutral profile.

    Policies are data, not callbacks. Executables are always probed live in the
    exact sandbox; ``minimum_evidence`` is the bar for the security capability
    claims, and ``deny_by_default_network`` is always required because no
    profile allows more than the package registries it names. ``declared`` is never accepted.
    """

    candidate: str
    minimum_evidence: Literal["available", "live_verified"]

    def __post_init__(self) -> None:
        if type(self.candidate) is not str or _CANDIDATE.fullmatch(self.candidate) is None:
            raise ValueError("candidate must be a portable lowercase admission candidate name.")
        if self.minimum_evidence not in ("available", "live_verified"):
            raise ValueError("minimum_evidence must be 'available' or 'live_verified'.")


#: Docker keeps exactly the bar a Docker-typed profile has always required. The
#: Cloud broker probes executables live but can only report its sandbox
#: guarantees as available, so its capabilities need ``available``.
_BUILTIN_EVIDENCE_POLICIES: Mapping[str, CodingToolchainEvidencePolicy] = MappingProxyType(
    {
        "docker": CodingToolchainEvidencePolicy("docker", "live_verified"),
        "cayu-cloud-sandbox": CodingToolchainEvidencePolicy("cayu-cloud-sandbox", "available"),
    }
)
_REGISTERED_EVIDENCE_POLICIES: dict[str, CodingToolchainEvidencePolicy] = {}
_EVIDENCE_POLICY_LOCK = threading.Lock()


def register_coding_toolchain_evidence_policy(policy: CodingToolchainEvidencePolicy) -> None:
    """Admit neutral toolchain profiles on runners of one new admission candidate.

    Built-in candidates (``docker``, ``cayu-cloud-sandbox``) can't be replaced,
    and a registered candidate can only be registered again with the same
    policy, so no registration can lower another backend's bar.
    """

    if type(policy) is not CodingToolchainEvidencePolicy:
        raise TypeError("policy must be an exact CodingToolchainEvidencePolicy.")
    if policy.candidate in _BUILTIN_EVIDENCE_POLICIES:
        raise ValueError(f"The built-in {policy.candidate!r} evidence policy can't be replaced.")
    with _EVIDENCE_POLICY_LOCK:
        existing = _REGISTERED_EVIDENCE_POLICIES.get(policy.candidate)
        if existing is not None and existing != policy:
            raise ValueError(f"{policy.candidate!r} already has a different evidence policy.")
        _REGISTERED_EVIDENCE_POLICIES[policy.candidate] = policy


def coding_toolchain_evidence_policy(candidate: str) -> CodingToolchainEvidencePolicy | None:
    """Return the policy for one admission candidate, or ``None`` when it has none."""

    builtin = _BUILTIN_EVIDENCE_POLICIES.get(candidate)
    if builtin is not None:
        return builtin
    with _EVIDENCE_POLICY_LOCK:
        return _REGISTERED_EVIDENCE_POLICIES.get(candidate)


@runtime_checkable
class _AdmittedRunner(Protocol):
    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate | None: ...


@runtime_checkable
class _RenewableAdmissionRunner(Protocol):
    async def refresh_execution_admission(self) -> None: ...


def coding_toolchain_runner_admission_failure(
    runner: object,
    *,
    profile: CodingToolchainProfile,
) -> str | None:
    """Return a stable refusal code unless the active runner proves this neutral profile.

    The runner's candidate selects a :class:`CodingToolchainEvidencePolicy`.
    The evidence must name this profile's fingerprint, show every required
    executable live, show a deny-by-default network at the policy's bar, and
    pass ``ExecutionRequirements.trusted`` admission. Untrusted-code isolation
    is never evaluated here, so this never makes a backend satisfy
    ``ExecutionRequirements.untrusted()``. Docker-typed profiles use
    ``docker_coding_toolchain_runner_admission_failure`` instead.
    """

    if type(profile) is not CodingToolchainProfile:
        raise TypeError("profile must be an exact CodingToolchainProfile.")
    if not isinstance(runner, _AdmittedRunner):
        return "toolchain_admission_unavailable"
    try:
        candidate = runner.execution_admission_candidate()
    except Exception:
        return "toolchain_admission_unavailable"
    if candidate is None:
        return "toolchain_admission_unavailable"
    if type(candidate) is not ExecutionAdmissionCandidate:
        return "toolchain_admission_mismatch"
    policy = coding_toolchain_evidence_policy(candidate.candidate)
    if policy is None:
        return "toolchain_admission_mismatch"
    evidence = candidate.evidence
    if evidence.subject != candidate.candidate:
        return "toolchain_admission_mismatch"
    if evidence.toolchain_profile_fingerprint != profile.fingerprint:
        return "toolchain_profile_drift"
    network = evidence.claim_for("deny_by_default_network")
    if (
        network is None
        or network.state in {"declared", "unsupported", "unverified"}
        or (policy.minimum_evidence == "live_verified" and network.state != "live_verified")
        or (network.state == "live_verified" and network.observation != "denied")
    ):
        return "toolchain_network_admission_missing"
    requirements = evidence.tool_requirements
    if requirements is None:
        return "toolchain_executable_admission_missing"
    for executable in profile.required_executables:
        observed = requirements.executable_for(executable)
        if observed is None or observed.state != "live_verified":
            return "toolchain_executable_admission_missing"
    admission = evaluate_execution_admission(
        candidate=candidate.candidate,
        requirements=ExecutionRequirements.trusted(
            network_access="deny_by_default",
            minimum_evidence=policy.minimum_evidence,
            required_executables=profile.required_executables,
        ),
        evidence=evidence,
        stage="pre_exposure",
        now=datetime.now(UTC),
    )
    if admission.status != "admitted":
        if any(
            refusal.code in {"future_evidence", "overlong_evidence", "stale_evidence"}
            for refusal in admission.refusals
        ):
            return "toolchain_admission_stale"
        return "toolchain_admission_invalid"
    return None


async def ensure_coding_toolchain_runner_admission(
    runner: object,
    *,
    profile: CodingToolchainProfile,
) -> str | None:
    """Renew stale evidence once, then validate the runner against the profile again.

    Accepts an exact neutral or Docker profile; a Docker profile keeps its
    Docker-only checks and refusal codes.
    """

    owned = owned_coding_toolchain_profile(profile)
    if type(owned) is not CodingToolchainProfile:
        from cayu.environments.docker_toolchains import (
            DockerCodingToolchainProfile,
            ensure_docker_coding_toolchain_runner_admission,
        )

        assert isinstance(owned, DockerCodingToolchainProfile)
        return await ensure_docker_coding_toolchain_runner_admission(runner, profile=owned)
    failure = coding_toolchain_runner_admission_failure(runner, profile=owned)
    if failure != "toolchain_admission_stale" or not isinstance(runner, _RenewableAdmissionRunner):
        return failure
    try:
        await runner.refresh_execution_admission()
    except Exception:
        # Admission probe diagnostics can contain deployment-private material.
        # Cancellation remains authoritative and is never swallowed here.
        return "toolchain_admission_unavailable"
    return coding_toolchain_runner_admission_failure(runner, profile=owned)


_SANDBOX_SHAPE_PROBE = (
    'for path in "$@"; do test -e "$path" || exit 73; done; '
    "machine=$(uname -m); "
    'case "$machine" in x86_64) machine=amd64;; aarch64) machine=arm64;; esac; '
    'printf "%s/%s\\n" "$(uname -s | tr A-Z a-z)" "$machine"'
)


async def run_coding_toolchain_admission_probes(
    runner: Runner,
    profile: CodingToolchainProfile,
) -> None:
    """Check one allocated sandbox against a neutral profile's own probes.

    For backends without Docker's container inspection (Docker runs its own
    stricter probes). It checks that every ``read_only_support_paths`` entry
    exists (it can't prove they are read-only), that the platform matches when
    the profile names an architecture, and then runs each admission probe in
    the profile's working directory, comparing its exit code and, when
    declared, the digest of its output. Failures raise ``CodingToolchainError``
    naming the probe.
    """

    owned = owned_coding_toolchain_profile(profile)
    if not isinstance(runner, Runner):
        raise TypeError("runner must be a Runner.")
    error_type = _toolchain_error_type(owned)
    try:
        shape = await runner.exec(
            ExecCommand.process(
                "/bin/sh", "-c", _SANDBOX_SHAPE_PROBE, "cayu-probe", *owned.read_only_support_paths
            ),
            cwd=owned.working_directory,
            timeout_s=10,
            output_limit_bytes=4096,
        )
    except Exception:
        raise error_type(
            "platform_probe_unavailable",
            "Toolchain sandbox platform could not be verified.",
        ) from None
    if shape.exit_code == 73:
        raise error_type(
            "support_paths_unavailable",
            "Toolchain read-only support paths are missing in the sandbox.",
            paths=owned.read_only_support_paths,
        )
    if shape.exit_code != 0 or shape.timed_out or shape.cancelled or shape.stdout_truncated:
        raise error_type(
            "platform_probe_unavailable",
            "Toolchain sandbox platform could not be verified.",
        )
    if owned.platform_architecture is not None and shape.stdout != (
        f"{owned.platform_os}/{owned.platform_architecture}\n"
    ):
        raise error_type(
            "platform_mismatch",
            "Toolchain sandbox platform does not match its admitted profile.",
        )
    for probe in owned.admission_probes:
        try:
            result = await runner.exec(
                ExecCommand.process(*probe.argv),
                cwd=owned.working_directory,
                timeout_s=probe.timeout_seconds,
                output_limit_bytes=probe.max_output_bytes,
            )
        except Exception:
            raise error_type(
                "admission_probe_unavailable",
                f"Toolchain admission probe {probe.probe_id!r} could not settle.",
            ) from None
        if result.timed_out:
            raise error_type(
                "admission_probe_timeout",
                f"Toolchain admission probe {probe.probe_id!r} timed out.",
            )
        mismatch = (
            result.cancelled
            or result.stdout_truncated
            or result.stderr_truncated
            or result.exit_code not in probe.expected_exit_codes
            or (
                probe.stdout_sha256 is not None
                and "sha256:" + sha256(result.stdout.encode("utf-8")).hexdigest()
                != probe.stdout_sha256
            )
        )
        if mismatch:
            raise error_type(
                "admission_probe_mismatch",
                f"Toolchain admission probe {probe.probe_id!r} did not match its declaration.",
            )


@runtime_checkable
class _DependencyWorkspace(Protocol):
    async def read_bytes(
        self,
        path: str,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> WorkspaceReadResult: ...


async def verify_coding_toolchain_dependencies(
    profile: CodingToolchainProfile,
    workspace: _DependencyWorkspace,
) -> None:
    """Fail before dispatch when the active workspace no longer matches the profile.

    Raises ``CodingToolchainError`` (``DockerCodingToolchainError`` for a
    Docker profile) with code ``dependency_inputs_unavailable`` or
    ``dependency_inputs_changed``.
    """

    owned = owned_coding_toolchain_profile(profile)
    if not isinstance(workspace, _DependencyWorkspace):
        raise TypeError("workspace must support bounded reads for dependency admission.")
    changed: list[str] = []
    unavailable: list[str] = []
    for dependency in owned.dependency_inputs:
        try:
            result = await workspace.read_bytes(
                dependency.path,
                offset=0,
                max_bytes=dependency.max_bytes + 1,
            )
            if type(result) is not WorkspaceReadResult:
                raise TypeError("Workspace dependency read returned an invalid result.")
            content = result.content
            truncated = result.truncated
            total_bytes = result.total_bytes
        except Exception:
            unavailable.append(dependency.path)
            continue
        if (
            type(content) is not bytes
            or type(truncated) is not bool
            or type(total_bytes) is not int
            or truncated
            or total_bytes > dependency.max_bytes
        ):
            unavailable.append(dependency.path)
            continue
        if not dependency.matches(content):
            changed.append(dependency.path)
    _raise_dependency_failure(owned, unavailable=unavailable, changed=changed)


def verify_local_coding_toolchain_dependencies(
    profile: CodingToolchainProfile,
    root: Path,
) -> None:
    """Verify source dependency inputs on the host without allocating a sandbox."""

    owned = owned_coding_toolchain_profile(profile)
    error_type = _toolchain_error_type(owned)
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path.")
    try:
        resolved_root = root.resolve(strict=True)
    except OSError:
        raise error_type(
            "source_workspace_unavailable",
            "Toolchain source workspace is unavailable.",
        ) from None
    changed: list[str] = []
    unavailable: list[str] = []
    try:
        root_fd = os.open(
            resolved_root,
            os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0),
        )
    except OSError:
        raise error_type(
            "source_workspace_unavailable",
            "Toolchain source workspace is unavailable.",
        ) from None
    try:
        for dependency in owned.dependency_inputs:
            try:
                content = _read_local_dependency_input(root_fd, dependency)
            except OSError:
                unavailable.append(dependency.path)
                continue
            if not dependency.matches(content):
                changed.append(dependency.path)
    finally:
        os.close(root_fd)
    _raise_dependency_failure(owned, unavailable=unavailable, changed=changed)


def _raise_dependency_failure(
    profile: CodingToolchainProfile,
    *,
    unavailable: list[str],
    changed: list[str],
) -> None:
    error_type = _toolchain_error_type(profile)
    if unavailable:
        raise error_type(
            "dependency_inputs_unavailable",
            f"Toolchain dependency inputs could not be verified ({len(unavailable)} of "
            f"{len(profile.dependency_inputs)} declared inputs are missing or unreadable in "
            f"the workspace{_named_paths(unavailable)}).",
            paths=tuple(unavailable),
        )
    if changed:
        remedy = (
            "a new admitted profile or build is required"
            if profile.rebuild_command is None
            else f"rebuild the toolchain with `{profile.rebuild_command}`"
        )
        raise error_type(
            "dependency_inputs_changed",
            f"Toolchain dependency inputs changed since the toolchain was built "
            f"({len(changed)} of {len(profile.dependency_inputs)} declared inputs"
            f"{_named_paths(changed)}); {remedy}.",
            paths=tuple(changed),
        )


def _named_paths(paths: list[str]) -> str:
    """``": a, b and 2 more"`` for the declared inputs a message may name."""

    named = [
        path
        for path in paths
        if len(path) <= _MESSAGE_MAX_PATH_CHARS and path.isprintable() and "`" not in path
    ][:_MESSAGE_MAX_NAMED_PATHS]
    if not named:
        return ""
    remaining = len(paths) - len(named)
    return ": " + ", ".join(named) + (f" and {remaining} more" if remaining else "")


def _read_local_dependency_input(
    root_fd: int,
    dependency: CodingDependencyInput,
) -> bytes:
    """Read one regular input without following a symlink below the source root."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    directory_flags = flags | os.O_DIRECTORY
    active_fd = os.dup(root_fd)
    file_fd: int | None = None
    try:
        parts = PurePosixPath(dependency.path).parts
        for component in parts[:-1]:
            next_fd = os.open(component, directory_flags, dir_fd=active_fd)
            os.close(active_fd)
            active_fd = next_fd
        file_fd = os.open(parts[-1], flags, dir_fd=active_fd)
        metadata = os.fstat(file_fd)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > dependency.max_bytes:
            raise OSError("Dependency input is not a bounded regular file.")
        chunks: list[bytes] = []
        remaining = dependency.max_bytes + 1
        while remaining > 0:
            chunk = os.read(file_fd, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        content = b"".join(chunks)
        if len(content) > dependency.max_bytes:
            raise OSError("Dependency input exceeds its declared byte limit.")
        final_metadata = os.fstat(file_fd)
        if (
            final_metadata.st_dev != metadata.st_dev
            or final_metadata.st_ino != metadata.st_ino
            or final_metadata.st_size != metadata.st_size
            or final_metadata.st_mtime_ns != metadata.st_mtime_ns
        ):
            raise OSError("Dependency input changed while it was observed.")
        return content
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(active_fd)


def _require_unique_sorted(values: list[str], *, field_name: str, key_name: str) -> None:
    """Name the first duplicate or out-of-order entry; these are application-owned names."""

    seen: set[str] = set()
    previous: str | None = None
    for value in values:
        if value in seen:
            raise ValueError(
                f"{field_name} must be unique and sorted by {key_name}; {value!r} is repeated."
            )
        if previous is not None and value < previous:
            raise ValueError(
                f"{field_name} must be unique and sorted by {key_name}; {value!r} must come "
                f"before {previous!r}."
            )
        seen.add(value)
        previous = value


def _validated_owned_argv(
    value: tuple[str, ...],
    *,
    field_name: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if type(value) is not tuple or (not value and not allow_empty):
        raise ValueError(f"{field_name} must be a nonempty tuple of strings.")
    total = 0
    for item in value:
        if type(item) is not str or not item or "\0" in item:
            raise ValueError(f"{field_name} entries must be nonempty strings without NULs.")
        try:
            encoded = item.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{field_name} entries must contain Unicode scalars.") from None
        if len(encoded) > MAX_STRUCTURED_COMMAND_ARG_BYTES:
            raise ValueError(f"{field_name} entries exceed their byte limit.")
        total += len(encoded)
    if total > MAX_STRUCTURED_COMMAND_TOTAL_ARG_BYTES:
        raise ValueError(f"{field_name} exceeds its aggregate byte limit.")
    return value


def _workspace_relative_path(value: str, *, field_name: str, allow_root: bool) -> str:
    path = require_durable_clean_nonblank(value, field_name)
    if "\\" in path or path.startswith("/"):
        raise ValueError(f"{field_name} must be a POSIX workspace-relative path.")
    parsed = PurePosixPath(path)
    if any(part in {"", ".."} or part in _PROTECTED_PATH_PARTS for part in parsed.parts):
        raise ValueError(f"{field_name} must stay outside protected workspace paths.")
    normalized = str(parsed)
    if normalized == ".":
        if not allow_root:
            raise ValueError(f"{field_name} cannot name the workspace root.")
        return normalized
    if normalized != path or any(part == "." for part in parsed.parts):
        raise ValueError(f"{field_name} must be normalized.")
    return normalized


def _validate_model_path_argument(argument: str, *, authority: CodingCommandAuthority) -> None:
    try:
        _validate_model_path_argument_impl(argument, authority=authority)
    except ValueError:
        raise CommandValidationError(CommandDenialCode.DISALLOWED_PATH) from None


def _validate_model_path_argument_impl(
    argument: str,
    *,
    authority: CodingCommandAuthority,
) -> None:
    path_text, separator, node_id = argument.partition("::")
    if any(character in path_text for character in _MODEL_CONTROL_CHARACTERS):
        raise ValueError("Structured command path contains expansion syntax.")
    if separator:
        if not authority.allow_pytest_node_ids or not node_id:
            raise ValueError("Structured command path does not allow a node selector.")
        if any(
            not part or re.fullmatch(r"[A-Za-z0-9_.\[\]-]+", part) is None
            for part in node_id.split("::")
        ):
            raise ValueError("Structured command node selector is invalid.")
    normalized = _workspace_relative_path(
        path_text,
        field_name="structured command path",
        allow_root=False,
    )
    parsed = PurePosixPath(normalized)
    if authority.positional_path_prefixes and not any(
        normalized == prefix or normalized.startswith(prefix + "/")
        for prefix in authority.positional_path_prefixes
    ):
        raise ValueError("Structured command path is outside its admitted scope.")
    if authority.positional_path_suffixes and parsed.suffix not in set(
        authority.positional_path_suffixes
    ):
        raise ValueError("Structured command path has an unsupported suffix.")


def _fingerprint(value: object, field_name: str) -> str:
    return "sha256:" + sha256(canonical_durable_json_bytes(value, field_name)).hexdigest()


__all__ = [
    "CODING_COMMAND_AUTHORITY_SCHEMA",
    "CODING_TOOLCHAIN_PROFILE_SCHEMA",
    "PACKAGE_REGISTRY_HOSTS",
    "REQUIRED_PROHIBITED_CAPABILITIES",
    "CodingAdmissionProbe",
    "CodingCommandAuthority",
    "CodingDependencyInput",
    "CodingDependencyPackage",
    "CodingDependencyProject",
    "CodingDependencyScript",
    "CodingFixedEnvironmentVariable",
    "CodingToolchainError",
    "CodingToolchainEvidencePolicy",
    "CodingToolchainProfile",
    "coding_toolchain_evidence_policy",
    "coding_toolchain_runner_admission_failure",
    "ensure_coding_toolchain_runner_admission",
    "owned_coding_toolchain_profile",
    "register_coding_toolchain_evidence_policy",
    "run_coding_toolchain_admission_probes",
    "verify_coding_toolchain_dependencies",
    "verify_local_coding_toolchain_dependencies",
]
