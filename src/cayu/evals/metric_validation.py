"""Offline diagnostics. Examples are display hints only, never parser defaults."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cayu._validation import MAX_DURABLE_JSON_NESTING
from cayu.evals._objective_fields import _MAX_ENTRIES, PROJECT_OBJECTIVES_MAX_BYTES
from cayu.evals.corpus import _PortableModel
from cayu.evals.metrics import (
    CustomMetricV1,
    ProjectMetricsV1,
    _id_key,
    _metric_id,
    _Source,
    _table,
    _term_problems,
)

_EXAMPLES = {
    "schema_version": "1",
    "metrics": "[[metrics]]",
    "correctness_target": '"0.9"',
    "id": '"custom.first_ready"',
    "display_name": '"First answer ready"',
    "meaning": '"Share of correct, formatted first answers."',
    "unit": '"fraction"',
    "currency": '"USD"',
    "direction": '"maximize"',
    "target": '"0.9"',
    "minimum_gain": '"0.05"',
    "domain": "{ min = 0, max = 1 }",
    "min": "0",
    "max": "1",
    "baseline": '{ kind = "sample", sample = "reviewed-panel" }',
    "baseline.kind": '"sample"',
    "sample": '"reviewed-panel"',
    "release": '"release-b"',
    "start": '"2025-01-01T00:00:00Z"',
    "end": '"2025-02-01T00:00:00Z"',
    "population": "[metrics.population]",
    "eligible": '"Questions with a reference at intake."',
    "unit_id": '"question"',
    "completion": '"closed"',
    "failure": '"A verified absence counts as a miss."',
    "reducer": '{ kind = "mean", contribution = "score" }',
    "reducer.kind": '"mean"',
    "population_id": '"panel"',
    "exposure_revision": '"v1"',
    "exposure": "100",
    "contribution": '"score"',
    "basis": '"binary_per_unit"',
    "stratum_field": '"category"',
    "numerator": '"ready"',
    "denominator": '"eligible"',
    "source": "[metrics.source]",
    "source.kind": '"named_check"',
    "binding": '"review-boundary"',
    "revision": '"v1"',
    "reference_revision": '"reference-v1"',
    "eval_target": '"checks:run"',
    "trial_observer": '"trial-observer"',
    "live_observer": '"live-observer"',
    "check": '"answer-format"',
    "scorer": '"reviewed-scorer"',
    "connection": '"outcomes"',
    "resource": '"settlements"',
    "observed_field": '"amount"',
    "event_id": '"settlement"',
    "evidence_fields": '["question", "closed"]',
    "decision": "[metrics.decision]",
    "independent_unit": '"question"',
    "strata": '[{ id = "all", weight = "1" }]',
    "weight": '"1"',
    "risk": '"0.05"',
    "power": '"0.8"',
    "max_correctness_loss": '"0"',
    "missing_evidence": '"require_complete"',
    "max_spend": '{ amount = "50", currency = "USD" }',
    "amount": '"50"',
}
_VARIANTS = {
    "source": ("named_check", "host_scorer", "connection"),
    "baseline": ("sample", "release_window"),
    "reducer": ("mean", "ratio_of_sums", "count"),
}
# Expand an absent table so a single edit can supply all its required leaves.
_REQUIRED = {
    "population": "eligible unit_id completion failure",
    "source": "kind binding revision reference_revision eval_target trial_observer live_observer evidence_fields",
    "decision": "independent_unit strata risk power max_correctness_loss max_spend missing_evidence",
    "max_spend": "amount currency",
    "baseline": "kind",
    "reducer": "kind",
}


class MetricDiagnosticV1(_PortableModel):
    metric_id: str | None = None
    code: str
    field: str
    message: str
    fix: str
    example: str

    def __str__(self) -> str:
        entry = f" {self.metric_id}" if self.metric_id else ""
        return (
            f"{self.code}{entry} {self.field} — {self.message} {self.fix} Example: {self.example}"
        )


class MetricDeclarationError(ValueError):
    def __init__(self, diagnostics: tuple[MetricDiagnosticV1, ...]) -> None:
        self.diagnostics = diagnostics
        super().__init__("\n".join(map(str, diagnostics)))


def _issue(
    path: str,
    message: str,
    fix: str,
    code: str = "metric_field_invalid",
    *,
    metric_id: str | None = None,
) -> MetricDiagnosticV1:
    field = path.rsplit(".", 1)[-1]
    key = re.sub(r"^metrics\[\d+\]\.", "", path)
    example = _EXAMPLES.get(key, _EXAMPLES.get(field, "[[metrics]]"))
    if field.startswith("evidence_fields["):
        example = '"question"'
    if field.startswith("strata["):
        example = '{ id = "all", weight = "1" }'
    if "strata[" in path and field == "id":
        example = '"all"'
    if field == "minimum_gain":
        fix += " Supply an absolute amount in the metric's unit and direction. The gain must strictly exceed it."
    if field == "max_correctness_loss":
        fix += " Use a fraction from 0 to 1. The loss margin is inclusive."
    if field == "kind" and key.split(".")[0] in _VARIANTS:
        fix = {
            "source": "Choose named_check with check, host_scorer with scorer, or connection with check, connection, resource, observed_field and event_id.",
            "baseline": "Choose sample with a sample ID, or release_window with release, start and end.",
            "reducer": "Choose mean with contribution, or ratio_of_sums with basis, numerator and denominator. For count give contribution, population_id, exposure_revision and exposure.",
        }[key.split(".")[0]]
    if code == "metric_field_unknown":
        example = (
            "schema_version = 1"
            if "." not in path
            else _EXAMPLES.get(key.split(".")[0], "[[metrics]]")
        )
    return MetricDiagnosticV1(
        metric_id=metric_id, code=code, field=path, message=message, fix=fix, example=example
    )


def _missing_count(name: str) -> int:
    return 1 + sum(_missing_count(child) for child in _REQUIRED.get(name, "").split())


def _missing(path: str, issues: _Diagnostics) -> None:
    name = path.rsplit(".", 1)[-1]
    if issues.full(_MISSING):
        issues.total += _missing_count(name)
        return
    issues.add(
        path,
        "Required term missing.",
        f"Add {name}.",
        {"trial_observer": "trial_source_missing", "live_observer": "live_source_missing"}.get(
            name, "metric_field_required"
        ),
    )
    for child in _REQUIRED.get(name, "").split():
        _missing(path + "." + child, issues)


def _path(loc: tuple[str | int, ...]) -> str:
    parts: list[str] = []
    for index, key in enumerate(loc):
        if isinstance(key, int):
            parts[-1] += f"[{key}]"
        elif not index or key not in _VARIANTS.get(str(loc[index - 1]), ()):
            parts.append(key)
    return ".".join(parts) or "metrics"


def _remedy(path: str, kind: str, reason: str) -> str:
    field = path.rsplit(".", 1)[-1]
    if kind in ("model_type", "model_attributes_type"):
        return "Use a TOML table for this term."
    if kind in ("too_short", "too_long"):
        return f"Supply between 1 and {_MAX_ENTRIES} entries."
    if field in {"start", "end"}:
        return "Use a valid UTC timestamp with whole seconds and quote it."
    if field in {
        "target",
        "minimum_gain",
        "min",
        "max",
        "risk",
        "power",
        "amount",
        "weight",
        "correctness_target",
        "max_correctness_loss",
    }:
        if kind == "value_error" and reason.startswith("Use "):
            return reason
        return "Supply a portable integer or a quoted canonical decimal without redundant zeros."
    if field == "schema_version":
        return "Set schema_version to the integer 1."
    if field == "release":
        return "Use a portable Release ID."
    if field == "unit":
        return (
            "Use an ID of at most 128 characters starting with a lowercase ASCII letter. "
            "Use lowercase ASCII letters and digits with single '.', '_' or '-' separators "
            "between nonempty segments."
        )
    if field == "currency":
        return "Use an uppercase currency code of at most 16 characters."
    if field == "direction":
        return "Choose maximize or minimize."
    if field == "basis":
        return "Choose binary_per_unit or general."
    if field == "missing_evidence":
        return "Choose require_complete or worst_case."
    if kind == "string_type":
        return "Supply a quoted string."
    if kind == "value_error":
        return reason
    return "Supply a value matching the example."


def _schema_issues(
    error: ValidationError, issues: _Diagnostics, prefix: str = "", *, skip_empty: bool = False
) -> None:
    errors = error.errors(include_url=False, include_context=False, include_input=False)
    parents = {item["loc"][:i] for item in errors for i in range(len(item["loc"]))}
    for item in errors:
        path = prefix.rstrip(".") if prefix and not item["loc"] else prefix + _path(item["loc"])
        kind = item["type"]
        if (skip_empty and not item["loc"]) or path in issues.domains:
            continue
        if kind in ("metric_terms", "metric_duplicate"):
            continue
        if kind == "too_short" and item["loc"] in parents:
            continue  # Invalid children were omitted from the validated list.
        if kind == "missing":
            _missing(path, issues)
        elif kind == "extra_forbidden":
            issues.add(path, "Unknown term.", "Remove this key.", "metric_field_unknown")
        elif kind in ("union_tag_invalid", "union_tag_not_found"):
            issues.add(
                path + ".kind",
                "Missing or unknown kind.",
                "Select a kind.",
                "metric_field_required"
                if kind == "union_tag_not_found"
                else "metric_field_invalid",
            )
        elif kind == "metric_id_reserved":
            issues.add(path, "Reserved metric ID.", item["msg"], kind)
        elif issues.full(_priority(path, "metric_field_invalid")):
            issues.total += 1
        else:
            reason = item["msg"].removeprefix("Value error, ")
            issues.add(path, "Invalid term.", _remedy(path, kind, reason))


def _relationships(
    data: dict[str, Any], eval_targets: tuple[str, ...] | None, issues: _Diagnostics
) -> None:
    seen: set[str] = set()
    entries = data.get("metrics")
    if not isinstance(entries, list):
        return
    for index, raw in enumerate(entries[:_MAX_ENTRIES]):
        if not isinstance(raw, dict):
            continue
        entry = _table(raw)
        prefix = f"metrics[{index}]."
        evaluator = _table(entry.get("source")).get("eval_target")
        if (
            eval_targets is not None
            and isinstance(evaluator, str)
            and evaluator not in eval_targets
        ):
            issues.add(
                prefix + "source.eval_target",
                "Unknown eval target.",
                "Choose a module:attribute listed in eval_targets.",
                "metric_eval_target_unknown",
            )
        metric_id = entry.get("id")
        if isinstance(metric_id, str):
            if _id_key(metric_id) in seen:
                issues.add(
                    prefix + "id",
                    "Repeated ID.",
                    "Use distinct IDs even when dots, underscores and hyphens are treated alike.",
                    "metric_duplicate",
                )
            seen.add(_id_key(metric_id))
        for field, fix in _term_problems(entry):
            # Specific fraction bounds also resolve the domain ordering error.
            if field.startswith("domain."):
                issues.domains.add(prefix + "domain")
            issues.add(
                prefix + field,
                "Inconsistent terms.",
                fix,
                {
                    "target": "metric_target_out_of_domain",
                    "minimum_gain": "metric_gain_invalid",
                }.get(field, "metric_terms"),
            )
        # A discriminated union skips all its fields if the tag is absent.
        source = entry.get("source")
        if isinstance(source, dict) and source.get("kind") not in _VARIANTS["source"]:
            try:
                _Source.model_validate({k: source[k] for k in _Source.model_fields if k in source})
            except ValidationError as exc:
                _schema_issues(exc, issues, prefix + "source.")


# Use the project entry budget for the entire report, including the omission notice.
_MAX_DIAGNOSTICS = _MAX_ENTRIES
_TARGET, _MISSING, _VALUE, _UNKNOWN = range(4)


def _priority(path: str, code: str) -> int:
    if code == "metric_field_unknown":
        return _UNKNOWN
    if code in {"metric_field_required", "trial_source_missing", "live_source_missing"}:
        return _MISSING
    if path.rsplit(".", 1)[-1] in {"eval_target", "target", "correctness_target"}:
        return _TARGET
    return _VALUE


class _Diagnostics:
    def __init__(self) -> None:
        self.groups: list[list[tuple[str, str, str, str]]] = [[], [], [], []]
        self.domains: set[str] = set()
        self.total = 0

    def full(self, priority: int) -> bool:
        return self.total >= _MAX_DIAGNOSTICS and not any(self.groups[priority + 1 :])

    def add(self, path: str, message: str, fix: str, code: str = "metric_field_invalid") -> None:
        # Share one budget. A later, higher-priority issue displaces the last
        # item of the lowest-priority group, preserving order within each group.
        priority = _priority(path, code)
        self.total += 1
        if self.total > _MAX_DIAGNOSTICS:
            for group in reversed(self.groups[priority + 1 :]):
                if group:
                    group.pop()
                    break
            else:
                return
        self.groups[priority].append((path, message, fix, code))

    def finish(self, data: dict[str, Any]) -> tuple[MetricDiagnosticV1, ...]:
        items = [item for group in self.groups for item in group]
        if self.total > _MAX_DIAGNOSTICS:
            omitted = self.total - _MAX_DIAGNOSTICS + 1
            items[-1] = (
                "metrics",
                f"{omitted} more diagnostics omitted.",
                "Correct the listed terms and validate again.",
                "metric_diagnostics_omitted",
            )
        entries = data.get("metrics")
        ids = {}
        if isinstance(entries, list) and len(entries) <= _MAX_ENTRIES:
            for i, entry in enumerate(entries):
                name = _table(entry).get("id")
                if isinstance(name, str):
                    try:
                        ids[f"metrics[{i}]"] = _metric_id(name)
                    except ValueError:
                        continue
        return tuple(_issue(*args, metric_id=ids.get(args[0].partition(".")[0])) for args in items)


def _field(path: str) -> str:
    # Match the durable error path budget. Keep both ends of a long unknown key.
    path = path.replace("\n", r"\n").replace("\r", r"\r")
    return path if len(path) <= 512 else path[:255] + "…" + path[-256:]


# tomllib can keep every prefix of a dotted key. Limit the chain before
# parsing, even on Python versions with no built-in key depth limit.
# The deepest term is metrics.decision.max_spend.currency. Skip strings and
# comments so prose and quoted keys may contain any dots.
_MAX_KEY_PARTS = 4
# tomllib records prefixes for dotted keys, headers and collection assignments.
# Allow even a file packed with the deepest repeatable header (three prefixes
# per line). Denser unknown namespaces can otherwise consume hundreds of MiB.
_MAX_TABLE_PREFIXES = 3 * (PROJECT_OBJECTIVES_MAX_BYTES // len("[[metrics.decision.strata]]\n"))


def _toml_marks(source: str, marks: str) -> Iterator[int]:
    """Positions outside strings and comments, with one forward pass and fixed lookahead."""
    quote = ""
    comment = False
    skip_until = 0
    for pos, char in enumerate(source):
        if pos < skip_until:
            continue
        if comment:
            if char != "\n":
                continue
            comment = False
        if quote:
            if char == "\\" and quote[0] == '"':
                skip_until = pos + 2
            elif char == quote[0] and source.startswith(quote, pos):
                skip_until = pos + len(quote)
                if len(quote) == 3:
                    # A multiline string may end with one or two literal quotes.
                    for _ in range(2):
                        if source.startswith(char, skip_until):
                            skip_until += 1
                quote = ""
            elif char == "\n" and len(quote) == 1:
                # Let tomllib locate the unterminated single-line string.
                return
        elif char == "#":
            comment = True
        elif char in "\"'":
            quote = char * 3 if source.startswith(char * 3, pos) else char
            skip_until = pos + len(quote)
        elif char in marks:
            yield pos


def _check_table_limits(source: str) -> None:
    # tomllib retains tuples for every dotted key prefix. A single 1,000-part
    # key can allocate roughly half a million tuple slots before we see a tree.
    prefixes = dots = 0
    previous = "\n"
    for pos in _toml_marks(source, ".,=\n[]{}"):
        char = source[pos]
        header = char == "[" and previous == "\n"
        collection = char in "[{" and previous == "="
        if char == "." or header or collection:
            prefixes += 1
            if prefixes > _MAX_TABLE_PREFIXES:
                raise _invalid(f"Reduce TOML table prefixes to at most {_MAX_TABLE_PREFIXES}.")
        dots = dots + 1 if char == "." else 0
        if dots >= _MAX_KEY_PARTS:
            line = source.count("\n", 0, pos) + 1
            column = pos - source.rfind("\n", 0, pos)
            raise _invalid(
                f"At line {line}, column {column}, a key has more than four dotted parts "
                "or text outside quotes contains dots. Reduce the nesting or quote the text."
            )
        previous = char


def _check_arrays(value: Any, issues: _Diagnostics, path: str = "", depth: int = 0) -> None:
    if depth > MAX_DURABLE_JSON_NESTING:
        raise _invalid("Reduce the TOML nesting.")
    if isinstance(value, list):
        if len(value) > _MAX_ENTRIES:
            issues.add(
                path,
                f"Array has {len(value)} entries. The limit is {_MAX_ENTRIES}.",
                "Reduce the number of entries.",
                "metric_array_too_long",
            )
            return
        for i, child in enumerate(value):
            _check_arrays(child, issues, _field(f"{path}[{i}]"), depth + 1)
    elif isinstance(value, dict):
        for key, child in value.items():
            name = key or '""'
            _check_arrays(child, issues, _field(f"{path}.{name}" if path else name), depth + 1)


@cache
def _term_names() -> frozenset[str]:
    # Filter names absent from every variant before Pydantic can allocate an
    # error per extra key. The model still checks which terms belong at each path.
    schema = ProjectMetricsV1.model_json_schema()
    return frozenset(
        key for model in (schema, *schema["$defs"].values()) for key in model.get("properties", {})
    )


def _unknown_terms(value: Any, issues: _Diagnostics, prefix: str = "") -> None:
    if isinstance(value, dict):
        for key in tuple(value):
            if key not in _term_names():
                del value[key]
                if issues.total >= _MAX_DIAGNOSTICS:
                    issues.total += 1
                    continue
                issues.add(
                    _field(prefix + (key or '""')),
                    "Unknown term.",
                    "Remove this key.",
                    "metric_field_unknown",
                )
            else:
                _unknown_terms(value[key], issues, prefix + key + ".")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _unknown_terms(child, issues, f"{prefix[:-1]}[{i}].")


def _validate(data: dict[str, Any], eval_targets: tuple[str, ...] | None) -> ProjectMetricsV1:
    issues = _Diagnostics()
    _check_arrays(data, issues)
    if issues.total:
        raise MetricDeclarationError(issues.finish(data))
    _unknown_terms(data, issues)
    _relationships(data, eval_targets, issues)

    # Bound the lifetime of Pydantic's error tree to a single metric. Even
    # legal array lengths can otherwise multiply strata errors by the file size.
    entries = data.get("metrics")
    invalid = False
    if isinstance(entries, list):
        for i, raw in enumerate(entries):
            try:
                CustomMetricV1.model_validate(raw)
            except ValidationError as exc:
                invalid = True
                _schema_issues(exc, issues, f"metrics[{i}].")
    try:
        # Still check root fields if an entry failed. Omission of the array
        # must not manufacture a complaint about an empty document.
        model = ProjectMetricsV1.model_validate(
            {k: v for k, v in data.items() if k != "metrics"} if invalid else data
        )
    except ValidationError as exc:
        _schema_issues(exc, issues, skip_empty=invalid)
        raise MetricDeclarationError(issues.finish(data)) from None
    if issues.total:
        raise MetricDeclarationError(issues.finish(data))
    return model


def _invalid(reason: str, code: str = "metrics_file_invalid") -> MetricDeclarationError:
    return MetricDeclarationError((_issue("metrics", "Invalid metrics file.", reason, code),))


def project_metrics_from_toml(
    source: str, *, eval_targets: tuple[str, ...] | None = None
) -> ProjectMetricsV1:
    """Validate a bounded metrics file, collecting independent remedies in one pass."""
    if type(source) is not str:
        raise _invalid("Supply UTF-8 text.")
    if source.startswith("\ufeff"):
        raise _invalid("Remove the byte-order mark and save as UTF-8.")
    try:
        if (
            len(source) > PROJECT_OBJECTIVES_MAX_BYTES
            or len(source.encode("utf-8")) > PROJECT_OBJECTIVES_MAX_BYTES
        ):
            raise _invalid(f"Use at most {PROJECT_OBJECTIVES_MAX_BYTES} UTF-8 bytes.")
    except UnicodeEncodeError as exc:
        raise _invalid("Supply UTF-8 text.") from exc
    _check_table_limits(source)
    try:
        data = tomllib.loads(source)
    except tomllib.TOMLDecodeError as exc:
        position = re.search(r"at line [0-9]+, column [0-9]+", str(exc))
        # Older parsers only say "at end of document" for an unfinished value.
        where = (
            position.group()
            if position
            else (
                f"at line {source.count(chr(10)) + 1}, column {len(source.rpartition(chr(10))[2]) + 1}"
            )
        )
        raise _invalid(f"Correct the TOML syntax {where}.") from exc
    except RecursionError as exc:
        raise _invalid("Reduce the TOML nesting.") from exc
    except ValueError as exc:
        # The integer conversion limit can fail before TOML supplies a position.
        raise _invalid("Use portable integers or quoted canonical decimals.") from exc
    return _validate(data, eval_targets)


def load_project_metrics(
    path: str | Path, *, eval_targets: tuple[str, ...] | None = None
) -> ProjectMetricsV1:
    """Read at most the same number of bytes as an objectives document."""
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(PROJECT_OBJECTIVES_MAX_BYTES + 1)
        return project_metrics_from_toml(raw.decode("utf-8"), eval_targets=eval_targets)
    except UnicodeDecodeError as exc:
        raise _invalid("Save the metrics file as UTF-8.") from exc
    except FileNotFoundError as exc:
        raise _invalid("Provide the declared metrics file.", "metrics_file_missing") from exc
    except OSError as exc:
        raise _invalid("Provide a readable metrics file at the declared path.") from exc
