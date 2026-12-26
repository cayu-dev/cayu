"""Project improvement declarations: objectives, improvement evals and evaluator-only paths.

A Cayu project declares what an improvement loop may optimize next to its
``eval_target``::

    [tool.cayu.improvement]
    objectives = "cayu-objectives.toml"
    corpora = ["evals/improvement.json"]
    evaluator_only_paths = ["evals/reference"]

The objectives live in their own versioned file so they stay outside every
candidate's mutable paths. Each part here is usable alone: the schema models, the
objectives parser and fingerprint, the ``[tool.cayu.improvement]`` model, the
project loader and the file-level validator.

The Runtime defines, loads, fingerprints and validates this declaration; it does not
enforce it. Loading imports no project code, runs no eval and grants no authority.
"""

from __future__ import annotations

import os
import stat
import sys
import tomllib
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from importlib.machinery import PathFinder, all_suffixes
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from pydantic import (
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from cayu._validation import copy_durable_json_object
from cayu.evals._objective_fields import (
    _MAX_ENTRIES,
    PROJECT_OBJECTIVES_MAX_BYTES,
    _module_attribute,
)
from cayu.evals.benchmark_package import (
    _BENCHMARK_MANIFEST_NAME,
    _benchmark_manifest_path,
    _contains_symlink,
    _is_normalized_relative_posix_path,
    load_benchmark_package,
)
from cayu.evals.corpus import (
    _CURRENCY_PATTERN,
    _bounded_durable_text,
    _canonical_decimal_text,
    _content_revision,
    _model_content_revision,
    _ordered_sequence_input,
    _portable_id,
    _PortableModel,
    _SchemaV1PortableModel,
    load_eval_corpus,
)
from cayu.evals.execution_comparison import CorpusRegressionKind
from cayu.evals.metric_validation import (
    MetricDeclarationError,
    MetricDiagnosticV1,
    _check_table_limits,
    load_project_metrics,
)
from cayu.evals.metrics import ProjectMetricsV1, project_metrics_fingerprint

PROJECT_OBJECTIVES_SCHEMA_VERSION = 1
PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION = 1
SAMPLED_REVIEW_RATE_MAX_BPS = 10_000

_MAX_PATH_CHARS = 512
_MAX_NAME_CHARS = 256
_MAX_CURRENCY_CHARS = 16
_MAX_SECONDS = 30 * 24 * 60 * 60
_PYPROJECT = "pyproject.toml"


class ProjectImprovementError(ValueError):
    """A project declaration could not be loaded."""

    def __init__(
        self,
        message: str,
        *,
        diagnostics: tuple[MetricDiagnosticV1, ...] = (),
    ) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _project_path(value: str, field_name: str) -> str:
    _bounded_durable_text(value, field_name, max_chars=_MAX_PATH_CHARS, nonblank=True, clean=True)
    if not _is_normalized_relative_posix_path(value):
        raise ValueError(f"`{field_name}` must be a normalized project-relative POSIX path.")
    return value


def _path_key(value: str) -> str:
    """A comparison key that matches paths the way default macOS and Windows resolve them.

    Those filesystems open the same file for names that differ only in case or in
    Unicode normalization, so the key folds both (canonical caseless matching).
    Windows also ignores trailing dots and spaces in each name.
    """

    trimmed = "/".join(part.rstrip(" .") for part in value.split("/"))
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", trimmed).casefold())


def _has_ambiguous_suffix(path: str) -> bool:
    return any(part.endswith((" ", ".")) for part in path.split("/"))


def _unique_paths(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    for value in values:
        _project_path(value, field_name)
    if len({_path_key(value) for value in values}) != len(values):
        raise ValueError(f"`{field_name}` must not repeat a path, ignoring case.")
    return values


def _key_parts(value: str) -> tuple[str, ...]:
    return tuple(part for part in _path_key(value).split("/") if part)


def _paths_overlap(first: str, second: str) -> bool:
    return _parts_overlap(_key_parts(first), _key_parts(second))


def _parts_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    shorter = min(len(left), len(right))
    return left[:shorter] == right[:shorter]


def _path_within(path: str, directory: str) -> bool:
    # Literal components: folding case would accept a path in a sibling directory that
    # differs only in case, which a case-sensitive filesystem keeps apart.
    inner = PurePosixPath(path).parts
    outer = PurePosixPath(directory).parts
    return inner[: len(outer)] == outer


# What Python's file finder loads by module name, on any platform: the check may run on
# another machine than the project. Source is .py (and .pyw on Windows), bytecode .pyc.
_SOURCE_SUFFIXES = frozenset({"py", "pyw", "pyc"})
# Extension modules may put any ABI tag before the last suffix (mod.abi3.so): .so on
# Linux and macOS, .pyd on Windows, .dll on Cygwin, .fwork on iOS.
_EXTENSION_SUFFIXES = frozenset({"so", "pyd", "dll", "fwork"})


def _import_names(parts: tuple[str, ...]) -> set[tuple[str, ...]]:
    """The module names a path could be imported by, from the project root or ``src/``.

    A last component without a dot may be a folder, or a link to one, and so a package.
    Any other file that Python does not import has no names. The folder ``src`` is an
    import root as well: its empty name is the prefix of every module in it.
    """
    *folders, filename = parts
    stem, dot, tags = filename.partition(".")
    suffix = tags.rpartition(".")[2]
    if suffix == "pyc" and folders[-1:] == ["__pycache__"]:
        folders.pop()  # Python can run this instead of the source beside the folder.
    elif dot and tags not in _SOURCE_SUFFIXES and suffix not in _EXTENSION_SUFFIXES:
        return set()
    # Debug builds on Windows load mod_d.pyd as mod.
    stems = {stem, stem.removesuffix("_d")} if suffix == "pyd" else {stem}
    names = {
        tuple(folders) if dot and name == "__init__" else (*folders, name) for name in stems if name
    }
    return names | {
        name[1:] for name in names if name[:1] == ("src",) and (len(name) > 1 or not dot)
    }


def _takes_import_of(candidate: tuple[str, ...], protected: tuple[str, ...]) -> bool:
    """Whether Python could import ``candidate`` where it now finds ``protected``.

    An extension module or a package wins over a source file of the same name, and
    ``pkg.py`` over a folder ``pkg`` without an initializer. A folder without one never
    wins over a module file, so files under ``mod/`` may stand beside ``mod.py``.
    """
    names = _import_names(candidate)
    if not names:
        return False
    package = candidate[:-1] if candidate[-1].startswith("__init__.") else None
    if package and package[-1] == "__pycache__":
        package = package[:-1]
    # A folder's own initializer runs before the modules in it but replaces none of them.
    # The protected paths name the initializers that must not change.
    initializes = package is not None and protected[: len(package)] == package
    # Every module in a protected folder is protected, whatever its name. A file without a
    # suffix is no module, so there it matters only where it has a protected name.
    all_inside = "." not in protected[-1] and "." in candidate[-1]
    for other in _import_names(protected):
        for name in names:
            if name == other or (all_inside and name[: len(other)] == other):
                return True
            if other[: len(name)] == name and not initializes:
                return True
    return False


def editing_scope_allows_path(
    path: str,
    *,
    scope: Literal["restricted", "whole_agent"] | None,
    body_paths: list[str] | tuple[str, ...],
    protected_paths: list[str] | tuple[str, ...],
) -> bool:
    """Whether a candidate may edit ``path``, from a declaration's sealed lists alone.

    Pass ``mutable_surfaces.scope``, ``mutable_surfaces.body_paths`` and the declaration's
    ``protected_paths``, all plain data. Nothing is read from disk, so the check can run
    later, in another process, without the project.

    It refuses a path that overlaps a protected one, a file Python could import in place
    of a protected module, local state under an explicit scope, and any path that is not
    a normalized project-relative POSIX path. Protection wins over ``body_paths``. Only
    ``whole_agent`` allows a path outside ``body_paths``.

    Raises ``ValueError`` when the lists cannot have come from a declaration: an unknown
    scope, a list that is not a list or tuple of normalized paths, or a ``whole_agent``
    scope with body paths or without protected paths.

    This is a lexical test. The host must still check the proposed tree for links.
    """
    if scope not in (None, "restricted", "whole_agent"):
        raise ValueError("scope must be 'restricted', 'whole_agent' or None.")
    for field_name, values in (("body_paths", body_paths), ("protected_paths", protected_paths)):
        for value in _ordered_sequence_input(values, field_name):
            _project_path(value, field_name)
    if scope == "whole_agent" and (body_paths or not protected_paths):
        raise ValueError("whole_agent scope needs protected_paths and must omit body_paths.")
    try:
        _project_path(path, "candidate path")
    except ValueError:
        return False
    if _has_ambiguous_suffix(path):
        return False
    candidate = _key_parts(path)
    for value in protected_paths:
        protected = _key_parts(value)
        if _parts_overlap(candidate, protected) or _takes_import_of(candidate, protected):
            return False
    if scope is not None:
        from cayu.evals._improvement_scope import local_state

        if local_state(path):
            return False
    return scope == "whole_agent" or any(_path_within(path, body) for body in body_paths)


class CorrectnessFloorV1(_PortableModel):
    """One suite whose compared results must not regress on the named dimensions.

    ``suite_id`` is the portable suite ID the corpus or benchmark package uses. The
    metrics are the regression dimensions ``cayu eval compare`` reports.
    """

    suite_id: StrictStr
    # Spelled out so schema version 1 keeps its meaning if `cayu eval compare` grows
    # a new regression dimension.
    metrics: tuple[CorpusRegressionKind, ...] = (
        CorpusRegressionKind.STATUS,
        CorpusRegressionKind.SCORE,
        CorpusRegressionKind.RELIABILITY,
    )

    @field_validator("suite_id")
    @classmethod
    def validate_suite_id(cls, value: str, info) -> str:
        return _portable_id(value, info.field_name)

    @field_validator("metrics", mode="before")
    @classmethod
    def validate_metrics_order(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @field_validator("metrics")
    @classmethod
    def validate_metrics(
        cls, value: tuple[CorpusRegressionKind, ...]
    ) -> tuple[CorpusRegressionKind, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("Correctness floor metrics must be a non-empty set.")
        order = tuple(CorpusRegressionKind)
        return tuple(sorted(value, key=order.index))


class MandatoryControlV1(_PortableModel):
    """A tool or approval gate that the current policy requires a person to approve.

    Without ``approval_gate`` the entry covers every gate on the tool. The field
    names match the tool-authorization grant control, so a grant service can take
    these entries as given.
    """

    tool_name: StrictStr
    approval_gate: StrictStr | None = None

    @field_validator("tool_name")
    @classmethod
    def validate_tool_name(cls, value: str, info) -> str:
        return _bounded_durable_text(
            value, info.field_name, max_chars=_MAX_NAME_CHARS, nonblank=True, clean=True
        )

    @field_validator("approval_gate")
    @classmethod
    def validate_approval_gate(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _bounded_durable_text(
            value, info.field_name, max_chars=_MAX_NAME_CHARS, nonblank=True, clean=True
        )


class CostTargetV1(_PortableModel):
    """A cost goal per verified completion, as a canonical decimal amount."""

    amount: StrictStr
    currency: StrictStr = "USD"

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, value: str, info) -> str:
        return _canonical_decimal_text(value, info.field_name)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str, info) -> str:
        value = _bounded_durable_text(
            value, info.field_name, max_chars=_MAX_CURRENCY_CHARS, nonblank=True, clean=True
        )
        if _CURRENCY_PATTERN.fullmatch(value) is None:
            raise ValueError("currency must use uppercase ASCII letters, digits, '.', '_', or '-'.")
        return value


class ObjectiveTargetsV1(_PortableModel):
    """What "better" means: goals per verified completion, not enforced limits."""

    cost_per_verified_completion: CostTargetV1 | None = None
    seconds_per_verified_completion: StrictInt | None = Field(default=None, ge=1, le=_MAX_SECONDS)
    # Human-attention requests (approvals, questions) per verified completion.
    human_attention_requests_per_verified_completion: StrictStr | None = None

    @field_validator("human_attention_requests_per_verified_completion")
    @classmethod
    def validate_attention(cls, value: str | None, info) -> str | None:
        return None if value is None else _canonical_decimal_text(value, info.field_name)


def _requests_project_scope(surface: Mapping[str, object]) -> bool:
    # The report writer must protect the same inputs even on a validation error.
    return (
        surface.get("scope") is not None
        or not surface.get("body_paths")
        or bool(surface.get("protected_paths"))
    )


class MutableSurfacesV1(_PortableModel):
    """Requested file scope, independent of permission to change models or execution."""

    scope: Literal["restricted", "whole_agent"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    protected_paths: tuple[StrictStr, ...] = Field(
        default=(), max_length=_MAX_ENTRIES, exclude_if=lambda value: not value
    )
    body_paths: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    execution_profile: StrictBool = False
    model_per_step: StrictBool = False

    @model_validator(mode="before")
    @classmethod
    def infer_scope(cls, value: object) -> object:
        # A plain path list already represents restricted editing. Preserve its
        # declaration fingerprint when no additional exclusions are requested.
        if isinstance(value, Mapping):
            surface = cast("Mapping[str, object]", value)
            if surface.get("scope") is None and _requests_project_scope(surface):
                scope = "restricted" if surface.get("body_paths") else "whole_agent"
                return {**surface, "scope": scope}
        return value

    @field_validator("body_paths", "protected_paths", mode="before")
    @classmethod
    def validate_body_paths_order(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @field_validator("body_paths", "protected_paths")
    @classmethod
    def validate_body_paths(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        return tuple(sorted(_unique_paths(value, info.field_name)))

    @model_validator(mode="after")
    def validate_scope(self) -> MutableSurfacesV1:
        if self.scope is not None and any(
            _has_ambiguous_suffix(path) for path in (*self.body_paths, *self.protected_paths)
        ):
            raise ValueError("Scope paths must not contain ambiguous trailing dots or spaces.")
        if self.scope == "whole_agent" and self.body_paths:
            raise ValueError("whole_agent scope must omit body_paths.")
        # Restricted editing without body paths states that no file may change.
        if self.scope is None and self.protected_paths:
            raise ValueError("protected_paths requires an explicit scope.")
        return self


ApprovalRequirement = Literal["person"]


class ApprovalRulesV1(_PortableModel):
    """Who must approve each kind of change. Schema version 1 requires a person for all."""

    body_paths: ApprovalRequirement = "person"
    execution_profile: ApprovalRequirement = "person"
    model_per_step: ApprovalRequirement = "person"
    autonomy_grant: ApprovalRequirement = "person"


class ProjectObjectivesV1(_SchemaV1PortableModel):
    """The versioned objectives document a project's ``[tool.cayu.improvement]`` names."""

    correctness_floor: tuple[CorrectnessFloorV1, ...] = Field(min_length=1, max_length=_MAX_ENTRIES)
    mandatory_controls: tuple[MandatoryControlV1, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    targets: ObjectiveTargetsV1 = Field(default_factory=ObjectiveTargetsV1)
    mutable_surfaces: MutableSurfacesV1 = Field(default_factory=MutableSurfacesV1)
    approval_rules: ApprovalRulesV1 = Field(default_factory=ApprovalRulesV1)
    # Share of autonomously granted decisions a person still reviews, in basis
    # points (500 = 5%), so the fingerprinted document never holds a float.
    sampled_review_rate_bps: StrictInt = Field(ge=0, le=SAMPLED_REVIEW_RATE_MAX_BPS)

    @field_validator("correctness_floor", "mandatory_controls", mode="before")
    @classmethod
    def validate_order(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    # Entries are sorted so the fingerprint does not depend on authoring order.
    @field_validator("correctness_floor")
    @classmethod
    def validate_floor(
        cls, value: tuple[CorrectnessFloorV1, ...]
    ) -> tuple[CorrectnessFloorV1, ...]:
        suite_ids = [entry.suite_id for entry in value]
        if len(set(suite_ids)) != len(suite_ids):
            raise ValueError("Correctness floor entries must name each suite once.")
        return tuple(sorted(value, key=lambda entry: entry.suite_id))

    @field_validator("mandatory_controls")
    @classmethod
    def validate_controls(
        cls, value: tuple[MandatoryControlV1, ...]
    ) -> tuple[MandatoryControlV1, ...]:
        keys = [(entry.tool_name, entry.approval_gate) for entry in value]
        if len(set(keys)) != len(keys):
            raise ValueError("Mandatory controls must not repeat a tool and gate.")
        whole_tools = {tool for tool, gate in keys if gate is None}
        if any(gate is not None and tool in whole_tools for tool, gate in keys):
            raise ValueError(
                "A mandatory control for one gate is redundant with the same tool's "
                "entry without approval_gate."
            )
        return tuple(sorted(value, key=lambda entry: (entry.tool_name, entry.approval_gate or "")))


def project_objectives_fingerprint(objectives: ProjectObjectivesV1) -> str:
    """Return the ``sha256:`` content revision missions and receipts cite.

    The fingerprint covers the validated document, defaults included, in canonical
    JSON. Comments, formatting, key order and entry order do not change it.
    """

    if type(objectives) is not ProjectObjectivesV1:
        raise TypeError("objectives must be a ProjectObjectivesV1.")
    validated = ProjectObjectivesV1.model_validate(objectives.model_dump(mode="json"))
    return _model_content_revision(validated, "project objectives")


def project_objectives_from_toml(source: str) -> ProjectObjectivesV1:
    """Parse and validate one objectives document from TOML text."""

    # A character count above the limit already exceeds it in bytes, so only text
    # that might fit is encoded to measure.
    if (
        type(source) is not str
        or len(source) > PROJECT_OBJECTIVES_MAX_BYTES
        or len(source.encode("utf-8")) > PROJECT_OBJECTIVES_MAX_BYTES
    ):
        raise ValueError("Project objectives must be bounded TOML text.")
    try:
        decoded = tomllib.loads(source)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Project objectives are not valid TOML: {exc}") from exc
    except RecursionError as exc:
        raise ValueError("Project objectives exceed the supported TOML nesting.") from exc
    if type(decoded.get("schema_version")) is not int:
        raise ValueError(f"schema_version must be the integer {PROJECT_OBJECTIVES_SCHEMA_VERSION}.")
    return ProjectObjectivesV1.model_validate(
        copy_durable_json_object(decoded, "project objectives")
    )


def load_project_objectives(path: str | Path) -> ProjectObjectivesV1:
    """Read at most the objectives byte limit, then parse and validate it."""

    with Path(path).open("rb") as stream:
        raw = stream.read(PROJECT_OBJECTIVES_MAX_BYTES + 1)
    if len(raw) > PROJECT_OBJECTIVES_MAX_BYTES:
        raise ValueError(f"Project objectives exceed {PROJECT_OBJECTIVES_MAX_BYTES} bytes.")
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Project objectives must be UTF-8.") from exc
    return project_objectives_from_toml(source)


class HostScorerV1(_PortableModel):
    """The scorer that decides every case of one eval target in the evaluator's process.

    It runs outside the process of the agent being evaluated and judges what the
    agent's run recorded, so a candidate never grades itself. ``entry_point`` is a
    ``module:attribute`` callable that returns the checks for each case ID.
    ``withheld`` lists files the scorer reads, such as reference answers; each must
    lie under an evaluator-only path so it stays out of the evaluated agent's tree.
    """

    entry_point: StrictStr
    withheld: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)

    @field_validator("entry_point")
    @classmethod
    def validate_entry_point(cls, value: str, info) -> str:
        return _module_attribute(value, info.field_name)

    @field_validator("withheld", mode="before")
    @classmethod
    def validate_withheld_order(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @field_validator("withheld")
    @classmethod
    def validate_withheld(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        return tuple(sorted(_unique_paths(value, info.field_name)))


class HeldOutSplitV1(_PortableModel):
    """The file naming one eval target's sealed cases; every other case is a development case.

    An improvement run searches on development cases and accepts a change only on
    the sealed ones. ``split`` must lie under an evaluator-only path. The Runtime
    validates this pointer, not the file's contents.
    """

    split: StrictStr

    @field_validator("split")
    @classmethod
    def validate_split(cls, value: str, info) -> str:
        return _project_path(value, info.field_name)


def _empty(value: Mapping[str, object]) -> bool:
    return not value


class ProjectImprovementConfigV1(_PortableModel):
    """The ``[tool.cayu.improvement]`` table of a project's ``pyproject.toml``.

    Paths are project-relative. ``eval_targets`` use the ``module:attribute`` form
    of ``[tool.cayu].eval_target``; ``corpora`` are portable corpus files and
    ``benchmark_packages`` are package directories or manifests. Evaluator-only
    paths hold material a candidate must never see, such as reference answers and
    expected states.

    ``host_scorers`` and ``held_out`` are keyed by a declared eval target. Both are
    left out of the serialized table while empty, so a declaration that uses neither
    serializes, and is fingerprinted, exactly as one written without them.
    """

    objectives: StrictStr
    metrics: StrictStr | None = Field(default=None, exclude_if=lambda v: v is None)
    eval_targets: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    corpora: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    benchmark_packages: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    evaluator_only_paths: tuple[StrictStr, ...] = Field(default=(), max_length=_MAX_ENTRIES)
    host_scorers: dict[StrictStr, HostScorerV1] = Field(
        default_factory=dict, max_length=_MAX_ENTRIES, exclude_if=_empty
    )
    held_out: dict[StrictStr, HeldOutSplitV1] = Field(
        default_factory=dict, max_length=_MAX_ENTRIES, exclude_if=_empty
    )

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, value: str | None) -> str | None:
        return None if value is None else _project_path(value, "metrics")

    @field_validator("objectives")
    @classmethod
    def validate_objectives(cls, value: str, info) -> str:
        return _project_path(value, info.field_name)

    @field_validator(
        "eval_targets", "corpora", "benchmark_packages", "evaluator_only_paths", mode="before"
    )
    @classmethod
    def validate_order(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @field_validator("eval_targets")
    @classmethod
    def validate_eval_targets(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        for target in value:
            _module_attribute(target, info.field_name)
        if len(set(value)) != len(value):
            raise ValueError("`eval_targets` must not repeat a target.")
        return tuple(sorted(value))

    # Sorted like the objectives' entries, so the declaration fingerprint does not
    # depend on authoring order.
    @field_validator("corpora", "benchmark_packages", "evaluator_only_paths")
    @classmethod
    def validate_paths(cls, value: tuple[str, ...], info) -> tuple[str, ...]:
        return tuple(sorted(_unique_paths(value, info.field_name)))

    @field_validator("host_scorers", "held_out")
    @classmethod
    def validate_per_target(cls, value: dict[str, Any]) -> dict[str, Any]:
        return dict(sorted(value.items()))

    @model_validator(mode="after")
    def validate_evals(self) -> ProjectImprovementConfigV1:
        if self.metrics is not None and any(
            _paths_overlap(self.metrics, p) for p in (self.objectives, _PYPROJECT)
        ):
            raise ValueError(
                "Name a separate metrics file outside the objectives and project files."
            )
        if not (self.eval_targets or self.corpora or self.benchmark_packages):
            raise ValueError(
                "[tool.cayu.improvement] must name at least one of eval_targets, corpora, "
                "or benchmark_packages."
            )
        for field_name, entries in (
            ("host_scorers", self.host_scorers),
            ("held_out", self.held_out),
        ):
            for target in entries:
                if target not in self.eval_targets:
                    raise ValueError(
                        f"`{field_name}` names {target}, which is not one of `eval_targets`."
                    )
        # Both hold material a candidate must never see, which is what evaluator-only
        # paths are for, and only those are kept out of the evaluated agent's tree.
        evaluator_only = (
            *(
                ("host_scorers", target, "withheld", path)
                for target, scorer in self.host_scorers.items()
                for path in scorer.withheld
            ),
            *(
                ("held_out", target, "split", entry.split)
                for target, entry in self.held_out.items()
            ),
        )
        for table, target, field_name, path in evaluator_only:
            if not any(_path_within(path, other) for other in self.evaluator_only_paths):
                raise ValueError(
                    f"`{table}` entry for {target}: `{field_name}` {path} must lie under one "
                    "of `evaluator_only_paths`, so a candidate never sees it."
                )
        return self


def project_improvement_fingerprint(
    config: ProjectImprovementConfigV1,
    objectives: ProjectObjectivesV1,
    *,
    metrics: ProjectMetricsV1 | None = None,
) -> str:
    """Return the ``sha256:`` content revision of the whole improvement declaration.

    It covers the ``[tool.cayu.improvement]`` table and fingerprints of both declared documents,
    so changing which evals are declared or which paths stay evaluator-only changes
    it even when the objectives file does not. Entry order does not change it. It
    identifies the declaration, not the content of the files it names: corpora and
    benchmark packages carry their own content revisions.
    """

    if type(config) is not ProjectImprovementConfigV1:
        raise TypeError("config must be a ProjectImprovementConfigV1.")
    return _declaration_fingerprint(
        config,
        project_objectives_fingerprint(objectives),
        project_metrics_fingerprint(metrics) if metrics is not None else None,
    )


def _declaration_fingerprint(
    config: ProjectImprovementConfigV1, objectives_fingerprint: str, metrics_fingerprint: str | None
) -> str:
    validated = ProjectImprovementConfigV1.model_validate(config.model_dump(mode="json"))
    if (validated.metrics is None) != (metrics_fingerprint is None):
        raise ValueError("Supply a metrics document exactly when the improvement table names one.")
    return _content_revision(
        {
            **({"metrics_fingerprint": metrics_fingerprint} if metrics_fingerprint else {}),
            "improvement": validated.model_dump(mode="json"),
            "objectives_fingerprint": objectives_fingerprint,
        },
        "project improvement declaration",
    )


@dataclass(frozen=True)
class _ModuleResolution:
    files: tuple[Path, ...]
    complete: bool


def _resolve_module(
    root: Path,
    target: str,
    *,
    lookups: set[Path] | None = None,
    import_roots: tuple[Path, ...] | None = None,
    packages: dict[Path, str] | None = None,
) -> _ModuleResolution:
    """Locate an import without running it. Keep its inputs even if lookup stops early."""
    names = target.partition(":")[0].split(".")
    search = (
        [str(root), str(root / "src"), *sys.path]
        if import_roots is None
        else [str(path) for path in import_roots]
    )
    files: list[Path] = []
    for index, name in enumerate(names):
        # Record the search before asking for the winner. Even a successful
        # lookup can be displaced by a new module in a different location.
        if lookups is not None:
            lookups.update(Path(parent) / name for parent in search if isinstance(parent, str))
        # Search a single component within its parent's locations. A dotted
        # namespace lookup would require the parent to be in sys.modules.
        try:
            spec = PathFinder.find_spec(name, search)
        except (OSError, ValueError):
            if lookups is not None:
                # A failed search cannot establish all the report exclusions.
                raise
            spec = None
        if spec is not None and spec.has_location and spec.origin is not None:
            files.append(Path(spec.origin))
            if packages is not None:
                stop = index if spec.submodule_search_locations is None else index + 1
                packages[files[-1]] = ".".join(names[:stop])
        locations = spec.submodule_search_locations if spec is not None else None
        if spec is None or (locations is None and index + 1 < len(names)):
            if lookups is not None and index + 1 < len(names):
                # An unavailable package can hide the rest of the lookup.
                # Protect its subtree without expanding a long missing suffix.
                files.extend(Path(parent) / name for parent in search if isinstance(parent, str))
            return _ModuleResolution(tuple(files), False)
        if locations is not None:
            search = list(locations)
            if not spec.has_location and index + 1 == len(names):
                return _ModuleResolution(tuple(files), False)
    return _ModuleResolution(tuple(files), True)


def _benchmark_package_directory(root: Path, relative: str) -> str:
    """The directory ``load_benchmark_package`` reads a declared package's inputs from.

    A declared manifest file names the directory that contains it, which is ``.`` for
    a manifest at the project root. Any other path, including one that does not exist
    yet, is taken as the package directory itself.
    """

    if (root / relative).is_file():
        return str(PurePosixPath(relative).parent)
    return relative


def _benchmark_package_protected_path(root: Path, relative: str) -> str:
    # Keep the serialized mutation boundary project-relative. A root manifest
    # is a placement error and prevents file output in report_inputs().
    directory = _benchmark_package_directory(root, relative)
    path = root / relative
    if path.name == _BENCHMARK_MANIFEST_NAME and not path.exists():
        directory = str(PurePosixPath(relative).parent)
    return relative if directory == "." else directory


# Declaration inputs and their expansion for report protection. [] visits
# array elements, * visits per-target records and @key visits their keys.
# Every partial lookup keeps the inputs already identified, even on load failure.
#
# - pyproject.toml is implicit at each discovery level. objectives and metrics
#   name individual files and lead to the pointers in those documents.
# - path and private protect a file by name and identity, or a directory and
#   every descendant. Private files count independently of evaluator-only roots.
# - package covers the manifest and the whole package directory, whether
#   named directly or through its manifest. A root manifest prevents file
#   output because the loader can read inputs anywhere in the project.
# - module protects the files found so far and all import candidates in
#   each prefix search. Only the concrete files enter the mutation boundary.
# - mutable protects a named body file. Mutable directories permit reports.
_INPUT_POINTERS = {
    "improvement": {
        "objectives": "objectives",
        "metrics": "metrics",
        "corpora[]": "path",
        "benchmark_packages[]": "package",
        "evaluator_only_paths[]": "path",
        "eval_targets[]": "module",
        "host_scorers.*.entry_point": "module",
        "host_scorers.@key": "module",
        "held_out.@key": "module",
        "host_scorers.*.withheld[]": "private",
        "held_out.*.split": "private",
    },
    "objectives": {
        "mutable_surfaces.body_paths[]": "mutable",
        "mutable_surfaces.protected_paths[]": "path",
    },
    "metrics": {"metrics[].source.eval_target": "module"},
}


class _InexactInputs(Exception):
    """A report cannot safely be written. Only include fixed, public reasons."""


def _pointer_values(value: Any, parts: list[str], field: str) -> Iterator[str]:
    # Only the schema path recurses, never an arbitrary container from the file.
    if not parts:
        if not isinstance(value, str) or "\x00" in value:
            raise _InexactInputs(f"{field} must name an input with a string without NUL")
        yield value
    elif parts[0] == "[]":
        if not isinstance(value, (list, tuple)) or len(value) > _MAX_ENTRIES:
            raise _InexactInputs(f"{field} must be an array of at most {_MAX_ENTRIES} entries")
        for item in value:
            yield from _pointer_values(item, parts[1:], field)
    elif not isinstance(value, Mapping):
        raise _InexactInputs(f"the table containing {field} is invalid")
    elif parts[0] in {"*", "@key"}:
        if len(value) > _MAX_ENTRIES:
            raise _InexactInputs(f"{field} has more than {_MAX_ENTRIES} targets")
        for key, item in value.items():
            if parts[0] == "@key":
                yield from _pointer_values(key, [], field)
            else:
                yield from _pointer_values(item, parts[1:], field)
    elif parts[0] in value:
        # Absence is a schema question. A present pointer must be understood.
        yield from _pointer_values(value[parts[0]], parts[1:], field)


def _pointers(scope: str, table: object) -> Iterator[tuple[str, str]]:
    for field, kind in _INPUT_POINTERS[scope].items():
        parts = field.replace("[]", ".[]").split(".")
        for value in _pointer_values(table, parts, field.replace("[]", "")):
            yield kind, value


def _protected_paths(root: Path, config: ProjectImprovementConfigV1) -> tuple[str, ...]:
    """Compact mutation boundary, preserving the order and bytes of earlier declarations."""
    paths = {_PYPROJECT: None}
    for kind, value in _pointers("improvement", config.model_dump()):
        if kind == "module":
            for path in _resolve_module(root, value).files:
                if path.is_relative_to(root):
                    paths[path.relative_to(root).as_posix()] = None
        elif kind == "package":
            paths[_benchmark_package_protected_path(root, value)] = None
        elif kind != "private":  # Already covered by validated evaluator-only roots.
            paths[value] = None
    return tuple(paths)


@dataclass(frozen=True)
class ProjectImprovementDeclaration:
    """One project's loaded improvement declaration and its identities.

    ``objectives_fingerprint`` identifies the objectives file alone;
    ``declaration_fingerprint`` also covers the declared evals and evaluator-only paths.
    ``metrics`` and its fingerprint are present only for an explicit metrics file.
    ``protected_paths`` are the project-relative paths that must stay outside every
    mutable surface: ``pyproject.toml``, objectives and metrics files, every declared corpus,
    benchmark package directory and evaluator-only path, and the module file of each
    eval target and host scorer found in the checkout. Explicit scopes also reserve
    operator paths, owner exclusions and local imports of host scorers. Withheld
    files and held-out splits lie under an evaluator-only path.
    """

    root: Path
    pyproject: Path
    config: ProjectImprovementConfigV1
    objectives: ProjectObjectivesV1
    objectives_fingerprint: str
    declaration_fingerprint: str
    protected_paths: tuple[str, ...]
    metrics: ProjectMetricsV1 | None = None
    metrics_fingerprint: str | None = None
    evaluator_dependency_paths: tuple[str, ...] = ()

    def allows_body_path(self, path: str) -> bool:
        """Test a proposed file path against the declaration after checkout validation.

        This is a lexical test. The host must verify the launch and the proposed
        tree separately. A parent cannot replace a directory holding a denial.
        ``editing_scope_allows_path`` gives the same answer from the sealed lists.
        """
        surface = self.objectives.mutable_surfaces
        return editing_scope_allows_path(
            path,
            scope=surface.scope,
            body_paths=surface.body_paths,
            protected_paths=self.protected_paths,
        )


def _contained(root: Path, relative: str) -> Path:
    path = root.joinpath(*PurePosixPath(relative).parts)
    if _contains_symlink(root, path):
        raise ProjectImprovementError(f"{relative}: project paths must not contain symbolic links.")
    if not path.resolve().is_relative_to(root):
        raise ProjectImprovementError(f"{relative}: path is outside the project.")
    return path


def _metrics_path_issue(message: str, code: str = "metric_path_invalid") -> MetricDiagnosticV1:
    return MetricDiagnosticV1(
        code=code,
        field="tool.cayu.improvement.metrics",
        message=message,
        fix="Name a separate regular file within the project, using a relative path without links.",
        example='metrics = "cayu-metrics.toml"',
    )


@dataclass(frozen=True)
class _ReportInputs:
    paths: dict[Path, bool]
    lookups: set[Path]
    root: Path | None = None
    relative_paths: dict[str, bool] = dataclass_field(default_factory=dict)

    def candidates(self) -> Iterator[Path]:
        """Expand the recorded searches lazily, including package precedence."""
        suffixes = all_suffixes()
        for stem in self.lookups:
            yield stem
            for suffix in suffixes:
                yield stem.with_suffix(suffix)
                yield stem / ("__init__" + suffix)


def _input_document(root: Path, name: str, scope: str) -> dict[str, Any]:
    """Only a complete document can establish its inputs, even on schema errors."""
    try:
        path = _contained(root, name)
        if not stat.S_ISREG(path.stat().st_mode):
            raise _InexactInputs(f"the {scope} file is not a regular file")
        with path.open("rb") as stream:
            raw = stream.read(PROJECT_OBJECTIVES_MAX_BYTES + 1)
        if len(raw) > PROJECT_OBJECTIVES_MAX_BYTES:
            raise _InexactInputs(f"the {scope} file exceeds 1 MiB")
        text = raw.decode("utf-8")
        if scope == "metrics":
            _check_table_limits(text)
        return tomllib.loads(text)
    except (OSError, ValueError, RecursionError) as exc:
        raise _InexactInputs(f"the {scope} file could not be read and parsed in full") from exc


@dataclass(frozen=True)
class _ImprovementSource:
    pyproject: Path
    improvement: object

    def report_inputs(self) -> _ReportInputs:
        """Publish a snapshot only after every named document and pointer succeeded."""
        root = self.pyproject.parent
        root_str = str(root)
        sep = os.sep
        posix_fast_path = os.name == "posix" and sep == "/"
        prefix = root_str if root_str.endswith(sep) else root_str + sep
        paths: dict[Path, bool] = {}
        relative_paths: dict[str, bool] = {}
        lookups: set[Path] = set()
        modules: set[str] = set()
        validated: set[str] = set()
        protect_dependencies = False
        documents: list[tuple[str, Any]] = [("improvement", self.improvement)]
        while documents:
            scope, table = documents.pop()
            if scope == "objectives":
                surface = table.get("mutable_surfaces", {})
                protect_dependencies = isinstance(surface, dict) and _requests_project_scope(
                    surface
                )
            for kind, value in _pointers(scope, table):
                if kind == "module":
                    try:
                        modules.add(_module_attribute(value, "eval target"))
                    except ValueError as exc:
                        raise _InexactInputs(
                            "a module reference must use module:attribute syntax"
                        ) from exc
                else:
                    if value not in validated:
                        try:
                            _project_path(value, "input")
                        except ValueError as exc:
                            raise _InexactInputs(
                                "an input is not a normalized project-relative path"
                            ) from exc
                        validated.add(value)
                    tree = kind in {"path", "private", "package"}
                    relative_paths[value] = relative_paths.get(value, False) or tree
                    if kind in {"objectives", "metrics"}:
                        documents.append((kind, _input_document(root, value, kind)))
                    else:
                        path = Path(prefix + value) if posix_fast_path else root / value
                        # A missing input still has a definite name. A link loop or
                        # unreadable parent invalidates the entire snapshot.
                        try:
                            path.stat()
                        except (FileNotFoundError, NotADirectoryError):
                            present = False
                        else:
                            present = True
                        if kind == "package":
                            # Match the loader for every existing file or directory.
                            # An absent benchmark.json still reserves its parent.
                            manifest = (
                                _benchmark_manifest_path(path)
                                if present or path.name == _BENCHMARK_MANIFEST_NAME
                                else path / _BENCHMARK_MANIFEST_NAME
                            )
                            if manifest.parent == root:
                                raise _InexactInputs(
                                    "a benchmark manifest at the project root needs its own directory"
                                )
                            manifest_parent_rel = manifest.parent.relative_to(root).as_posix()
                            manifest_rel = manifest.relative_to(root).as_posix()
                            relative_paths[manifest_parent_rel] = True
                            relative_paths.setdefault(manifest_rel, False)
        for target in modules:
            for path in _resolve_module(root, target, lookups=lookups).files:
                if path.is_relative_to(root):
                    rel = path.relative_to(root).as_posix()
                    if rel in relative_paths:
                        relative_paths[rel] = True
                        continue
                paths[path] = True
        if protect_dependencies:
            # Follow scorer pointers even if other fields fail model validation.
            from cayu.evals._improvement_scope import OPERATOR_PATHS, scorer_dependencies

            denied = set(OPERATOR_PATHS)
            scorers = _pointer_values(
                self.improvement, ["host_scorers", "*", "entry_point"], "scorer"
            )
            scorer_dependencies(root, scorers, modules, denied)
            for relative in denied:
                relative_paths[relative] = True
        return _ReportInputs(paths, lookups, root=root, relative_paths=relative_paths)

    def load(self) -> ProjectImprovementDeclaration:
        return _declaration(self.pyproject.parent, self.pyproject, self.improvement)


def _declaration(root: Path, pyproject: Path, improvement: object) -> ProjectImprovementDeclaration:
    if not isinstance(improvement, Mapping):
        raise ProjectImprovementError(f"{pyproject}: [tool.cayu.improvement] must be a table.")
    raw = dict(improvement)
    try:
        config = ProjectImprovementConfigV1.model_validate(raw)
    except ValidationError as exc:
        diagnostics = ()
        if "metrics" in raw and any(
            e["loc"] == ("metrics",) or (not e["loc"] and "separate metrics file" in e["msg"])
            for e in exc.errors(include_input=False)
        ):
            diagnostics = (_metrics_path_issue("Invalid metrics path."),)
        raise ProjectImprovementError(
            f"{pyproject}: [tool.cayu.improvement]: {exc}", diagnostics=diagnostics
        ) from exc
    protected = _protected_paths(root, config)
    objectives_path = _contained(root, config.objectives)
    if not objectives_path.is_file():
        raise ProjectImprovementError(
            f"{pyproject}: objectives file {config.objectives} does not exist."
        )
    try:
        objectives = load_project_objectives(objectives_path)
    except (OSError, ValueError) as exc:
        raise ProjectImprovementError(f"{config.objectives}: {exc}") from exc
    dependencies: tuple[str, ...] = ()
    surface = objectives.mutable_surfaces
    if surface.scope is not None:
        from cayu.evals._improvement_scope import OPERATOR_PATHS, scorer_dependencies

        denied = {*protected, *OPERATOR_PATHS, *surface.protected_paths}
        dependencies = scorer_dependencies(
            root, (s.entry_point for s in config.host_scorers.values()), config.eval_targets, denied
        )
        protected = tuple(sorted(denied))
    metrics = None
    if config.metrics:
        try:
            path = _contained(root, config.metrics)
            if not path.is_file():
                raise MetricDeclarationError(
                    (
                        _metrics_path_issue(
                            "Provide a regular metrics file at the declared path.",
                            "metrics_file_missing",
                        ),
                    )
                )
            if path.stat().st_nlink > 1:
                raise MetricDeclarationError(
                    (_metrics_path_issue("Remove hard links to the metrics file."),)
                )
            metrics = load_project_metrics(path, eval_targets=config.eval_targets)
        except (OSError, ValueError) as exc:
            diagnostics = (
                exc.diagnostics
                if isinstance(exc, MetricDeclarationError)
                else (_metrics_path_issue(str(exc)),)
            )
            raise ProjectImprovementError(
                f"{config.metrics}: {exc}", diagnostics=diagnostics
            ) from exc
    metrics_fingerprint = project_metrics_fingerprint(metrics) if metrics else None
    objectives_fingerprint = project_objectives_fingerprint(objectives)
    return ProjectImprovementDeclaration(
        root=root,
        pyproject=pyproject,
        config=config,
        objectives=objectives,
        objectives_fingerprint=objectives_fingerprint,
        declaration_fingerprint=_declaration_fingerprint(
            config, objectives_fingerprint, metrics_fingerprint
        ),
        protected_paths=protected,
        evaluator_dependency_paths=dependencies,
        metrics=metrics,
        metrics_fingerprint=metrics_fingerprint,
    )


def load_project_improvement(root: str | Path) -> ProjectImprovementDeclaration:
    """Load the declaration from ``root/pyproject.toml`` without searching elsewhere."""

    root = Path(root).resolve()
    pyproject = root / _PYPROJECT
    try:
        document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ProjectImprovementError(f"Could not read {pyproject}: {exc}") from exc
    except RecursionError as exc:
        raise ProjectImprovementError(f"{pyproject} exceeds the supported TOML nesting.") from exc
    tool = document.get("tool", {})
    cayu = tool.get("cayu", {}) if isinstance(tool, dict) else {}
    if not isinstance(cayu, dict) or "improvement" not in cayu:
        raise ProjectImprovementError(f"{pyproject}: [tool.cayu.improvement] is not configured.")
    return _declaration(root, pyproject, cayu["improvement"])


def discover_project_improvement(
    start: str | Path | None = None,
) -> ProjectImprovementDeclaration | None:
    """Find the nearest Cayu project from ``start`` upward and load its declaration.

    The search is the upward walk ``cayu eval run`` uses, stopping at the nearest
    ``pyproject.toml`` whose ``[tool.cayu]`` declares ``factory``, ``eval_target`` or
    ``improvement``. It returns ``None`` when there is no Cayu project or the nearest
    one declares no improvement table.
    """

    source = _discover_improvement(start)
    return source.load() if source is not None else None


def _discover_improvement(
    start: str | Path | None, *, report_issues: list[str] | None = None
) -> _ImprovementSource | None:
    from cayu.cli.project import ProjectError, discover_cayu_project_configuration

    try:
        discovered = discover_cayu_project_configuration(
            discovery_keys=("factory", "eval_target", "improvement"),
            start=None if start is None else Path(start),
            report_issues=report_issues,
        )
    except ProjectError as exc:
        raise ProjectImprovementError(str(exc)) from exc
    if discovered is None or "improvement" not in discovered.config:
        return None
    return _ImprovementSource(discovered.pyproject, discovered.config["improvement"])


def _problem_path(path: str) -> str:
    # A diagnostic can span lines, but a filename cannot start a new diagnostic.
    return path.replace("\n", r"\x0a")


def _body_conflict(declaration: ProjectImprovementDeclaration, body: str, protected: str) -> bool:
    if declaration.objectives.mutable_surfaces.scope == "restricted":
        return _path_within(_path_key(body), _path_key(protected))
    return _paths_overlap(body, protected)


def metric_project_diagnostics(
    declaration: ProjectImprovementDeclaration,
) -> tuple[MetricDiagnosticV1, ...]:
    if declaration.metrics is None:
        return ()
    diagnostics = []
    for body in declaration.objectives.mutable_surfaces.body_paths:
        path = declaration.config.metrics
        if path and _body_conflict(declaration, body, path):
            diagnostics.append(
                MetricDiagnosticV1(
                    code="metric_path_overlap",
                    field="mutable_surfaces.body_paths",
                    message=f"body path {_problem_path(body)} overlaps protected path {_problem_path(path)}.",
                    fix="Move the metrics file or narrow the mutable paths.",
                    example='body_paths = ["prompts"]',
                )
            )
    return tuple(diagnostics)


def validate_project_improvement(declaration: ProjectImprovementDeclaration) -> tuple[str, ...]:
    """Check the declaration against the checkout and return every problem found.

    Every corpus must be a file and load, every benchmark package must load,
    evaluator-only paths, body paths and withheld files must exist, each held-out
    split must be a file, each eval target's and host scorer's module and enclosing
    packages must be found inside the project so they can be protected, body paths
    must not fall inside protected paths, no file may cross the boundary by a
    symbolic or hard link, and each correctness-floor suite must appear in a declared corpus
    or package.
    Python ``eval_targets`` are never imported, so when any are declared, floor
    suites missing from the static evals are assumed to come from those targets.
    """

    root = declaration.root
    config = declaration.config
    problems = [str(d) for d in metric_project_diagnostics(declaration)]
    suite_ids: set[str] = set()

    def existing(relative: str, label: str) -> Path | None:
        try:
            path = _contained(root, relative)
        except ProjectImprovementError as exc:
            problems.append(f"{label} {_problem_path(str(exc))}")
            return None
        if not path.exists():
            problems.append(f"{label} {_problem_path(relative)} does not exist.")
            return None
        return path

    for relative in config.corpora:
        if (path := existing(relative, "corpus")) is not None:
            if not path.is_file():
                problems.append(f"corpus {_problem_path(relative)} is not a file.")
                continue
            try:
                suite_ids.update(suite.id for suite in load_eval_corpus(path).suites)
            except (OSError, ValueError) as exc:
                problems.append(f"corpus {_problem_path(relative)} is invalid: {exc}")
    manifests: dict[str, str] = {}
    for relative in config.benchmark_packages:
        if (path := existing(relative, "benchmark package")) is not None:
            if _benchmark_package_directory(root, relative) == ".":
                problems.append(
                    f"benchmark package {_problem_path(relative)} is at the project root; give it its own "
                    "directory so its inputs can be protected."
                )
            manifest = _benchmark_manifest_path(path).relative_to(root).as_posix()
            if (first := manifests.setdefault(_path_key(manifest), relative)) != relative:
                problems.append(
                    f"benchmark packages {_problem_path(first)} and {_problem_path(relative)} are the same package."
                )
                continue
            if existing(manifest, "benchmark package") is None:
                continue
            try:
                suite_ids.add(load_benchmark_package(path).package.suite.suite.id)
            except (OSError, ValueError) as exc:
                problems.append(f"benchmark package {_problem_path(relative)} is invalid: {exc}")
    for relative in config.evaluator_only_paths:
        existing(relative, "evaluator-only path")
    for scorer in config.host_scorers.values():
        for relative in scorer.withheld:
            existing(relative, "withheld file")
    for entry in config.held_out.values():
        if (path := existing(entry.split, "held-out split")) is not None and not path.is_file():
            problems.append(f"held-out split {_problem_path(entry.split)} is not a file.")
    labels = {target: "eval target" for target in config.eval_targets}
    for owner, scorer in config.host_scorers.items():
        labels.setdefault(scorer.entry_point, f"host scorer for {owner}")
    for target, label in labels.items():
        resolution = _resolve_module(root, target)
        if not resolution.complete:
            problems.append(f"{label} {target} cannot be found, so it cannot be protected.")
        for path in resolution.files:
            if path.is_relative_to(root):
                existing(path.relative_to(root).as_posix(), f"{label} {target} module")
            else:
                problems.append(
                    f"{label} {target} imports {_problem_path(str(path))}, which is outside the project, "
                    "so it cannot be protected."
                )
    existing(_PYPROJECT, "project file")
    protected = declaration.protected_paths
    surface = declaration.objectives.mutable_surfaces
    body_paths = surface.body_paths
    for relative in surface.protected_paths:
        existing(relative, "owner-protected path")
    for relative in body_paths:
        existing(relative, "body path")
        problems.extend(
            f"body path {_problem_path(relative)} overlaps protected path {_problem_path(other)}."
            for other in protected
            if other != config.metrics and _body_conflict(declaration, relative, other)
        )
    from cayu.evals._improvement_scope import boundary_problems

    problems.extend(boundary_problems(declaration))
    if not config.eval_targets:
        problems.extend(
            f"correctness floor suite {entry.suite_id} is not in any declared corpus or "
            "benchmark package."
            for entry in declaration.objectives.correctness_floor
            if entry.suite_id not in suite_ids
        )
    return tuple(problems)


def project_improvement_document(
    declaration: ProjectImprovementDeclaration,
    problems: tuple[str, ...] = (),
) -> dict[str, Any]:
    """A JSON-ready description of the declaration for clients outside Python."""

    return {
        "schema_version": PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION,
        "root": str(declaration.root),
        "pyproject": str(declaration.pyproject),
        "improvement": declaration.config.model_dump(mode="json"),
        "objectives": declaration.objectives.model_dump(mode="json"),
        **(
            {
                "metrics": declaration.metrics.model_dump(mode="json"),
                "metrics_fingerprint": declaration.metrics_fingerprint,
            }
            if declaration.metrics
            else {}
        ),
        "objectives_fingerprint": declaration.objectives_fingerprint,
        "declaration_fingerprint": declaration.declaration_fingerprint,
        "protected_paths": list(declaration.protected_paths),
        **(
            {
                "editing_scope": {
                    "requested": declaration.objectives.mutable_surfaces.scope,
                    "body_paths": list(declaration.objectives.mutable_surfaces.body_paths),
                    "protected_paths": list(declaration.protected_paths),
                    "evaluator_dependency_paths": list(declaration.evaluator_dependency_paths),
                    "requires_host_verification": True,
                }
            }
            if declaration.objectives.mutable_surfaces.scope is not None
            else {}
        ),
        "problems": list(problems),
    }


__all__ = [
    "PROJECT_IMPROVEMENT_DOCUMENT_SCHEMA_VERSION",
    "PROJECT_OBJECTIVES_MAX_BYTES",
    "PROJECT_OBJECTIVES_SCHEMA_VERSION",
    "SAMPLED_REVIEW_RATE_MAX_BPS",
    "ApprovalRulesV1",
    "CorrectnessFloorV1",
    "CostTargetV1",
    "HeldOutSplitV1",
    "HostScorerV1",
    "MandatoryControlV1",
    "MutableSurfacesV1",
    "ObjectiveTargetsV1",
    "ProjectImprovementConfigV1",
    "ProjectImprovementDeclaration",
    "ProjectImprovementError",
    "ProjectObjectivesV1",
    "discover_project_improvement",
    "editing_scope_allows_path",
    "load_project_improvement",
    "load_project_objectives",
    "project_improvement_document",
    "project_improvement_fingerprint",
    "project_objectives_fingerprint",
    "project_objectives_from_toml",
    "validate_project_improvement",
]
