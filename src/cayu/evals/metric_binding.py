"""Bind measurement, protocol and roster terms before any arithmetic."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BeforeValidator, Field, PrivateAttr, model_validator

from cayu.evals.metric_evidence import (
    EVAL_CORPUS_MAX_BYTES,
    MetricBuiltinV1,
    MetricContextV1,
    MetricEvidenceError,
    MetricIntakeV1,
    MetricSampleV1,
    MetricScopeV1,
    _Admission,
    _batch_digest,
    _check_context,
    _Digest,
    _digest,
    _Id,
    _IntakeIndex,
    _Map,
    _Name,
    _Natural,
    _public,
    _Record,
    _require,
    _Rows,
    _Time,
)
from cayu.evals.metric_exact import (
    _AnalysisRecord,
    _Positive,
    _Unit,
)
from cayu.evals.metrics import (
    CustomMetricV1,
    MetricCountV1,
    MetricDecisionV1,
    MetricRatioV1,
    MetricSpendV1,
    _Exact,
    _positive,
    _Probability,
    metric_measurement_fingerprint,
)

_Direction = Literal["maximize", "minimize"]
_LOCAL = "local_unverified"


class _Terms(_AnalysisRecord):
    """Public decision terms. Exact thresholds apply to every stage."""

    decision: MetricDecisionV1
    direction: _Direction
    correctness_direction: _Direction
    target: _Exact | None
    minimum_gain: Annotated[_Exact, AfterValidator(_positive)]
    cell_risk: _Map[_Probability]
    # The precision and work ceilings follow decimal and inline document limits.
    places: Annotated[_Positive, Field(le=64)]
    work_limit: Annotated[_Positive, Field(le=EVAL_CORPUS_MAX_BYTES)]
    mode: Literal["deterministic", "stochastic"]
    repeats: _Positive
    min_agreement: _Unit
    max_disagreement: _Unit | None
    expected_gain: Annotated[_Exact, AfterValidator(_positive)]
    required_gain: Annotated[_Exact, AfterValidator(_positive)]
    cap: MetricSpendV1

    @model_validator(mode="after")
    def allocation(self) -> Self:
        _require(
            set(self.cell_risk) == set(self.weights)
            and sum(map(F, self.cell_risk.values())) == F(self.decision.risk),
            "risk_allocation",
            "cell_risk",
        )
        _require(self.repeats >= 2, "invalid_range", "repeats")
        _require(
            (self.mode == "stochastic") == (self.max_disagreement is not None),
            "repeat_policy",
            "max_disagreement",
        )
        _require(F(self.expected_gain) > F(self.required_gain), "invalid_gain", "expected_gain")
        return self

    @property
    def weights(self) -> dict[str, F]:
        return {s.id: F(s.weight) for s in self.decision.strata}


class MetricThresholdsV1(_Terms):
    gain_unit: _Name
    rate_unit: Literal["fraction"]


class MetricProtocolV1(_Terms):
    checks: _Map[Literal["floor", "control"]]

    def public_terms(self, ctx: _Context) -> MetricThresholdsV1:
        return MetricThresholdsV1(
            **self.model_dump(exclude={"checks"}), gain_unit=_unit(ctx), rate_unit="fraction"
        )


class MetricAdapterV1(_AnalysisRecord):
    observer: _Id
    observer_revision: _Digest
    source_namespace: _Id
    mapping_revision: _Digest
    dependency_revision: _Digest
    dataset_revision: _Digest

    @classmethod
    def from_context(cls, context: MetricContextV1 | MetricDesignContextV1) -> Self:
        _require(
            isinstance(context, (MetricContextV1, MetricDesignContextV1)),
            "invalid_field",
            "context",
        )
        return cls.model_validate(context.model_dump(include=set(cls.model_fields)))


class MetricParityV1(_AnalysisRecord):
    fixture: _Digest
    trial: MetricAdapterV1
    live: MetricAdapterV1


class MetricProfileV1(_AnalysisRecord):
    organization: _Name
    agent: _Name
    release: _Name
    artifact: _Digest | None
    role: Literal["candidate", "incumbent", "seed"] | None


class MetricDesignContextV1(MetricAdapterV1):
    """A planned context has neither a store generation nor a grant."""

    subject: MetricProfileV1
    scope: MetricScopeV1
    definition: CustomMetricV1 | MetricBuiltinV1
    fields: _Map[Literal["text", "boolean", "integer", "decimal"]]
    scorer_revision: _Digest
    judgment_revision: _Digest
    reducer_revision: _Digest

    @model_validator(mode="after")
    def resolved(self) -> Self:
        _check_context(
            self.scope,
            self.subject.artifact,
            self.subject.role,
            self.definition,
            self.observer,
            self.fields,
        )
        return self

    @property
    def measurement_fingerprint(self) -> str:
        if isinstance(self.definition, CustomMetricV1):
            return metric_measurement_fingerprint(self.definition)
        return _digest("builtin_measurement", self.definition.model_dump(mode="json"))

    @property
    def input_schema_revision(self) -> str:
        return _digest("metric_input_schema", self.fields)

    @classmethod
    def from_context(cls, context: MetricContextV1 | MetricDesignContextV1) -> Self:
        _require(
            isinstance(context, (MetricContextV1, MetricDesignContextV1)),
            "invalid_field",
            "context",
        )
        return cls.model_validate(
            context.model_dump(exclude={"grant_revision": True, "subject": {"store_generation"}})
        )


_Context = MetricContextV1 | MetricDesignContextV1


class MetricTrialPositionV1(_AnalysisRecord):
    case_key: _Name
    repeat: _Natural
    unit_id: _Name
    conditions: _Digest
    group_id: _Name
    stratum: _Id

    @classmethod
    def from_row(cls, row: MetricIntakeV1) -> Self | None:
        _require(isinstance(row, MetricIntakeV1), "invalid_field", "row")
        trial = row.trial
        if trial is None:
            return None
        return cls(
            case_key=trial.case_key,
            repeat=trial.repeat,
            conditions=trial.conditions,
            unit_id=row.unit_id,
            group_id=row.group_id,
            stratum=row.stratum,
        )


def _positions(rows: tuple[MetricTrialPositionV1, ...], trial: bool = True) -> None:
    keys = {(r.case_key, r.repeat, r.unit_id) for r in rows}
    _require(bool(rows) == trial and len(keys) == len(rows), "position_mismatch", "positions")


def _available(when: str, by: str, path: str) -> None:
    _require(when <= by, "future_input", path)


def _admit(
    design: MetricDesignContextV1,
    roster: MetricRosterV1,
    path: str,
    prepared: str,
    frozen: str,
    *,
    fresh: bool = True,
) -> None:
    ctx = roster.context
    _match(ctx, design, _DESIGN, "context_mismatch", path + ".context")
    _match(ctx.subject, design.subject, _PROFILE, "context_mismatch", path + ".context.subject")
    for i, row in enumerate(roster.rows):
        if fresh:
            _require(prepared <= row.intake_at, "late_plan", "prepared_at")
        _available(row.intake_at, frozen, f"{path}.rows[{i}].intake_at")


def _check_positions(roster: MetricRosterV1, planned: tuple[MetricTrialPositionV1, ...]) -> None:
    actual = {MetricTrialPositionV1.from_row(row) for row in roster.rows}
    _require(actual == set(planned), "position_mismatch", "positions")


def _sample_time(sample: MetricSampleV1, frozen: str | None, completed: str, path: str) -> None:
    closed = sample.manifest.closed_at
    _available(closed, completed, path + ".manifest.closed_at")
    if frozen is not None:
        _require(
            frozen <= closed
            and all(frozen <= g.evidence.occurred_at for g in sample.contributions),
            "admission_order",
            "admission.frozen_at",
        )


# Keep the scope with each restricted digest. A trial name may be case-local.
_SourceKey = Annotated[
    tuple[_Digest, Literal["local", "fixed"]],
    BeforeValidator(lambda v: tuple(v) if isinstance(v, list) else v),
]


class MetricQualificationCommitmentV1(_AnalysisRecord):
    as_of: _Time
    intended: MetricDesignContextV1
    protocol: MetricProtocolV1
    parity: MetricParityV1
    result: Literal["qualified", "diagnostic_only"]
    source_digest: _Digest
    cases: _Rows[_Name]
    groups: _Rows[_Name]
    units: _Rows[_SourceKey]
    events: _Rows[_SourceKey]

    @property
    def proof_digest(self) -> str:
        return _batch_digest("qualification", self.model_dump(mode="json"))


def _direction(context: _Context) -> str:
    metric = context.definition
    if isinstance(metric, CustomMetricV1):
        return metric.direction
    return "maximize" if metric.id == "correctness" else "minimize"


def _origin(entry: _Admission) -> _SourceKey:
    return entry.source_unit, "local" if entry.schedule and not entry.event_field else "fixed"


def _events(sample: MetricSampleV1) -> Iterator[tuple[int, _SourceKey, _SourceKey, str]]:
    index = sample.manifest._intake
    for i, grade in enumerate(sample.contributions):
        ev = grade.evidence
        entry = index.by_key[ev.deduplication_key]
        unit = _origin(entry)
        # Use the evidence reader's ownership claims. An attempt and a
        # request cannot share a receipt id. Event ids have a separate domain.
        for kind, _, identifier in entry.claims(ev):
            key = _digest(f"source_{kind}", [index.context.source_namespace, identifier])
            yield i, (key, "fixed" if kind == "receipt" else unit[1]), unit, kind


class MetricRosterV1(_AnalysisRecord):
    context: MetricContextV1
    rows: _Rows[MetricIntakeV1]
    fingerprint: _Digest

    _index: _IntakeIndex = PrivateAttr()

    @property
    def source_units(self) -> tuple[_SourceKey, ...]:
        """Restricted exclusion keys in canonical intake order."""
        return tuple(_origin(entry) for entry in self._index.by_key.values())

    @staticmethod
    def source_events(sample: MetricSampleV1) -> tuple[_SourceKey, ...]:
        """Restricted source event and receipt exclusions for a closed sample."""
        return tuple(event for _, event, _, _ in _events(MetricSampleV1.model_validate(sample)))

    @model_validator(mode="after")
    def intact(self) -> Self:
        self._index = _IntakeIndex(self.context, self.rows)
        _require(self._index.fingerprint == self.fingerprint, "digest_mismatch", "fingerprint")
        object.__setattr__(self, "rows", self._index.rows)
        metric = self.context.definition
        if isinstance(metric, CustomMetricV1) and isinstance(metric.reducer, MetricCountV1):
            _require(metric.reducer.exposure == len(self.rows), "exposure_mismatch", "rows")
        return self

    @classmethod
    @_public
    def freeze(cls, context: MetricContextV1, rows: Iterable[MetricIntakeV1]) -> Self:
        index = _IntakeIndex(
            MetricContextV1.model_validate(context),
            (MetricIntakeV1.model_validate(r) for r in rows),
        )
        return cls._from_index(index)

    @classmethod
    def _from_index(cls, index: _IntakeIndex) -> Self:
        return cls(context=index.context, rows=index.rows, fingerprint=index.fingerprint)


def _unit(ctx: _Context) -> str:
    metric = ctx.definition
    if isinstance(metric, CustomMetricV1) and isinstance(metric.reducer, MetricCountV1):
        return f"hits, of exposure {metric.reducer.exposure}"
    return "fraction" if _scale(ctx) is not None else "no exact scale"


def _scale(ctx: _Context) -> int | None:
    metric = ctx.definition
    if isinstance(metric, CustomMetricV1):
        if isinstance(metric.reducer, MetricCountV1):
            return metric.reducer.exposure
        if isinstance(metric.reducer, MetricRatioV1) and metric.reducer.basis == "binary_per_unit":
            return 1
    elif metric.id == "correctness":
        return 1
    return None


# Every role participates in owner, endpoint and adapter groups. The
# experiment and partition columns specify all remaining intake relations.
_Role = Literal["baseline", "reference", "stronger", "objective", "guard", "previous", "new"]
# endpoint, experiment, partition, purpose
_ROLES: dict[_Role, tuple[str, str, str, str]] = {
    "baseline": ("objective", "baseline", "baseline", "baseline"),
    "reference": ("objective", "panel", "panel", "qualification"),
    "stronger": ("objective", "panel", "panel", "qualification"),
    "objective": ("objective", "trial", "sealed", "comparison"),
    "guard": ("guard", "trial", "sealed", "comparison"),
    "previous": ("objective", "live", "previous", "comparison"),
    "new": ("objective", "live", "new", "comparison"),
}
# Relations other than equality, by unordered partition pair. An empty
# relation is deliberate (e.g. the two endpoints of a sealed experiment).
_RELATIONS = {
    ("baseline", "panel"): "disjoint",
    ("panel", "panel"): "profiles",
    ("sealed", "sealed"): "",
    ("new", "previous"): "windows",
}
_MEASUREMENT = (
    "measurement_fingerprint",
    "input_schema_revision",
    "scorer_revision",
    "judgment_revision",
    "reducer_revision",
)
_OWNER = ("organization", "agent")
_CAPTURE = tuple(MetricAdapterV1.model_fields)
_ASSIGNMENT = ("independent_unit", "stratum_field")
# Local across roles, fixed between each roster and its own sample.
_SAMPLE = tuple(k for k in MetricContextV1.model_fields if k != "grant_revision")
_ROW = tuple(MetricIntakeV1.model_fields)
_PROFILE = tuple(MetricProfileV1.model_fields)
_DESIGN = tuple(k for k in MetricDesignContextV1.model_fields if k != "subject")
_SEED = tuple(k for k in _PROFILE if k != "role")


def _project(record: _Record, fields: tuple[str, ...]) -> dict:
    return record.model_dump(mode="json", include=set(fields))


def _seed(subject: MetricProfileV1) -> dict:
    return _project(subject, _SEED)


def _route(ctx: _Context) -> tuple:
    # Only for routing. The matching slot still checks every bound leaf.
    return (
        (ctx.subject.role, ctx.definition.id)
        if ctx.scope.kind == "trial"
        else (ctx.scope.start, ctx.subject.release)
    )


def _match(left: _Record, right: _Record, fields: tuple[str, ...], code: str, path: str) -> None:
    a, b = _project(left, fields), _project(right, fields)
    for name in fields:
        _require(a[name] == b[name], code, f"{path}.{name}")


@dataclass(frozen=True)
class _Planned:
    context: MetricDesignContextV1
    rows: tuple[MetricIntakeV1, ...] = ()


@dataclass(frozen=True)
class _Slot:
    role: _Role
    path: str
    roster: MetricRosterV1 | _Planned
    arm: int = 0


@dataclass(frozen=True)
class _BoundSample:
    sample: MetricSampleV1
    # Objective cell by admission key, including for a built-in guard.
    cells: dict[str, str]
    partition: str
    origins: _Origins
    arm: int


@dataclass(frozen=True)
class _Owner:
    partition: str
    unit: str
    group: str | None = None
    cell: str | None = None
    # Origins pair across arms. Only citations belong to a single observation.
    run: tuple[int, str | None] | None = None


class _Origins:
    """One replay, including its reserved partitions. No history between calls."""

    def __init__(self, units: Iterable[_SourceKey] = (), events: Iterable[_SourceKey] = ()):
        self.units = set(units)
        self.events = set(events)
        self.ambiguous: set[str] = set()
        self.owners: dict[_SourceKey, _Owner] = {}
        self.observed: dict[_SourceKey, _Owner] = {}

    def _claim(self, key: _SourceKey, owner: _Owner, path: str, *, kind: str) -> None:
        claims = self.owners if kind == "unit" else self.observed
        reserved = self.units if kind == "unit" else self.events
        # Compare both kinds even when the first occurrence was ambiguous.
        # A local spelling must never mask a later proven conflict.
        for scope in ("fixed", "local"):
            prior = (key[0], scope)
            before = claims.get(prior)
            if before is None and prior not in reserved:
                continue
            if before is not None and (
                before.partition,
                before.unit,
                before.group,
                before.cell,
                before.run,
            ) == (owner.partition, owner.unit, owner.group, owner.cell, owner.run):
                continue
            if kind == "receipt":
                raise MetricEvidenceError("evidence_conflict", path + ".outcome")
            if "local" in (key[1], scope):
                self.ambiguous.add(owner.partition)
                if before:
                    self.ambiguous.add(before.partition)
            elif kind == "event":
                raise MetricEvidenceError("event_reused", path + ".source_event_id")
            elif before is None or (before.group, before.cell) == (owner.group, owner.cell):
                raise MetricEvidenceError("shared_unit", path + ".unit_id")
            else:
                field = "group_id" if before.group != owner.group else "stratum"
                raise MetricEvidenceError("assignment_mismatch", path + "." + field)
        claims.setdefault(key, owner)

    def admit(self, slot: _Slot, cells: dict[str, str]) -> None:
        if isinstance(slot.roster, MetricRosterV1):
            partition = _ROLES[slot.role][2]
            for i, (key, entry) in enumerate(slot.roster._index.by_key.items()):
                unit = _origin(entry)
                owner = _Owner(partition, unit[0], entry.row.group_id, cells[key])
                self._claim(unit, owner, f"{slot.path}.rows[{i}]", kind="unit")

    def observe(self, bound: _BoundSample, path: str) -> None:
        for i, event, unit, kind in _events(bound.sample):
            key = bound.sample.contributions[i].evidence.deduplication_key
            entry = bound.sample.manifest._intake.by_key[key]
            # The binder fixes one subject and scope per partition and arm
            # (one slot per panel profile or live window). Together with the
            # schedule and source unit this identifies the intake unit without
            # the metric, so two endpoints of that observation may share it.
            owner = _Owner(
                bound.partition,
                unit[0],
                run=(bound.arm, entry.schedule),
            )
            self._claim(event, owner, f"{path}.contributions[{i}].evidence", kind=kind)


def _terms(protocol: MetricProtocolV1, ctx: _Context) -> None:
    metric = ctx.definition
    _require(_direction(ctx) == protocol.direction, "protocol_mismatch", "protocol.direction")
    if metric.id == "correctness":
        _require(
            protocol.correctness_direction == "maximize",
            "protocol_mismatch",
            "protocol.correctness_direction",
        )
    if isinstance(metric, CustomMetricV1):
        for term in ("target", "minimum_gain"):
            _require(
                getattr(protocol, term) == getattr(metric, term),
                "protocol_mismatch",
                f"protocol.{term}",
            )
        for term in MetricDecisionV1.model_fields:
            _require(
                getattr(protocol.decision, term) == getattr(metric.decision, term),
                "protocol_mismatch",
                f"protocol.decision.{term}",
            )


class _Binder:
    """Bind roles to one value per group before any outcome is read."""

    def __init__(
        self,
        intended: MetricDesignContextV1,
        parity: MetricParityV1,
        protocol: MetricProtocolV1,
        slots: list[_Slot],
        concurrent: tuple[str, ...] | None = None,
        *,
        excluded_units: Iterable[_SourceKey] = (),
        excluded_events: Iterable[_SourceKey] = (),
    ):
        self.slots = slots
        self.cells: dict[str, dict[str, str]] = {}
        self.values: dict[tuple, object] = {}
        _require(
            intended.definition.id not in ("cost", "time", "attention"),
            "unsupported_qualification",
            "intended.definition.id",
        )
        _terms(protocol, intended)
        # Exact bounds cover the full support. No plan can relabel a
        # fraction as a percentage or compare hits with a narrower domain.
        metric = intended.definition
        scale = _scale(intended)
        if scale is not None:
            if isinstance(metric, MetricBuiltinV1):
                _require(
                    protocol.target is None or 0 <= F(protocol.target) <= 1,
                    "correctness_scale",
                    "protocol.target",
                )
                _require(
                    0 < F(protocol.minimum_gain) < 1,
                    "correctness_scale",
                    "protocol.minimum_gain",
                )
            elif isinstance(metric.reducer, MetricCountV1):
                _require(
                    metric.domain.min == "0" and metric.domain.max == str(scale),
                    "count_scale",
                    "intended.definition.domain",
                )
            else:
                # A fraction declaration already requires both bounds, zero and one.
                _require(metric.unit == "fraction", "binary_scale", "intended.definition.unit")
            _require(F(protocol.expected_gain) <= scale, "invalid_gain", "protocol.expected_gain")
        for kind in ("trial", "live"):
            adapter = getattr(parity, kind)
            if isinstance(intended.definition, CustomMetricV1):
                _require(
                    adapter.observer == getattr(intended.definition.source, kind + "_observer"),
                    "parity_binding_mismatch",
                    f"parity.{kind}",
                )
            for name in _CAPTURE:
                self.values["adapter", "objective", kind, name] = getattr(adapter, name)
        self._context(intended, "objective", "intended")
        positions: dict[tuple, str] = {}
        # The objective owns each cell even when a caller presents a guard first.
        for slot in sorted(slots, key=lambda item: item.role == "guard"):
            endpoint, experiment, _, _ = _ROLES[slot.role]
            ctx = slot.roster.context
            path = slot.path
            if slot.role == "guard":
                _require(
                    isinstance(ctx.definition, MetricBuiltinV1)
                    and ctx.definition.id == "correctness",
                    "guard_metric",
                    path + ".context.definition",
                )
                _require(
                    _direction(ctx) == protocol.correctness_direction,
                    "protocol_mismatch",
                    "protocol.correctness_direction",
                )
            self._context(ctx, endpoint, path + ".context")
            if experiment == "trial":
                for name, record in (("subject", ctx.subject), ("scope", ctx.scope)):
                    self._group(
                        ("arm", slot.arm, name),
                        record,
                        tuple(type(record).model_fields),
                        "arm_mismatch",
                        path + ".context." + name,
                    )
            if experiment in ("trial", "panel"):
                self._group(
                    ("scope", experiment),
                    ctx.scope,
                    tuple(type(ctx.scope).model_fields),
                    "scope_mismatch",
                    path + ".context.scope",
                )
            if (slot.role == "objective" and slot.arm == 1) or slot.role == "new":
                _terms(protocol, ctx)
                if isinstance(ctx.definition, CustomMetricV1) and isinstance(
                    intended.definition, CustomMetricV1
                ):
                    _require(
                        ctx.definition.baseline.model_dump()
                        == intended.definition.baseline.model_dump(),
                        "baseline_mismatch",
                        path + ".context.definition.baseline",
                    )
            if isinstance(slot.roster, _Planned):
                continue
            self.cells[path] = {}
            for i, (key, entry) in enumerate(slot.roster._index.by_key.items()):
                row = entry.row
                cell = row.stratum
                if experiment in ("trial", "panel"):
                    if entry.pair is None:
                        raise MetricEvidenceError("cohort_mismatch", path + ".context.scope.cohort")
                    pair, conditions = entry.pair
                    pos = (experiment, pair)
                    field = f"{path}.rows[{i}]"
                    self._one(
                        ("conditions", pos),
                        conditions,
                        "conditions_mismatch",
                        field + ".trial.conditions",
                    )
                    self._one(
                        ("schedule", pos, slot.arm),
                        entry.schedule,
                        "schedule_mismatch",
                        field + ".trial.scheduled_id",
                    )
                    self._one(("group", pos), row.group_id, "group_mismatch", field + ".group_id")
                    if endpoint == "guard":
                        cell = positions.get(pos, cell)
                    else:
                        _require(
                            positions.setdefault(pos, cell) == cell,
                            "cell_mismatch",
                            field + ".stratum",
                        )
                self.cells[path][key] = cell
            if experiment in ("trial", "panel"):
                keys = {e.pair[0] for e in slot.roster._index.by_key.values() if e.pair}
                self._one(
                    ("pairs", experiment),
                    keys,
                    "pair_set_mismatch",
                    path + ".rows",
                )
        for a, b in combinations(slots, 2):
            x, y = sorted((_ROLES[a.role][2], _ROLES[b.role][2]))
            relation = _RELATIONS[x, y]
            if relation == "disjoint":
                _isolate(b, *_exclusions([a.roster]))
            elif relation == "profiles":
                before, after = a.roster.context.subject, b.roster.context.subject
                _require(
                    (before.release, before.artifact) != (after.release, after.artifact),
                    "identical_profile",
                    b.path + ".context.subject",
                )
            elif relation == "windows":
                self._windows(a, b, concurrent)

        self.origins = _Origins(excluded_units, excluded_events)
        for slot in slots:
            self.origins.admit(slot, self.cells.get(slot.path, {}))

    def _one(self, key: tuple, value: object, code: str, path: str) -> None:
        _require(self.values.setdefault(key, value) == value, code, path)

    def _group(
        self, group: tuple, obj: object, fields: tuple[str, ...], code: str, path: str
    ) -> None:
        for name in fields:
            leaf = {"measurement_fingerprint": "definition", "input_schema_revision": "fields"}.get(
                name, name
            )
            self._one((*group, name), getattr(obj, name), code, f"{path}.{leaf}")

    def _context(self, ctx: _Context, endpoint: str, path: str) -> None:
        self._group(("owner",), ctx.subject, _OWNER, "owner_mismatch", path + ".subject")
        if isinstance(ctx.definition, CustomMetricV1):
            self._group(
                ("assignment", endpoint),
                ctx.definition.decision,
                _ASSIGNMENT,
                "protocol_mismatch",
                path + ".definition.decision",
            )
        self._group(("metric", endpoint), ctx, _MEASUREMENT, "measurement_mismatch", path)
        self._group(("adapter", endpoint, ctx.scope.kind), ctx, _CAPTURE, "capture_mismatch", path)

    def _windows(self, a: _Slot, b: _Slot, assignment: tuple[str, ...] | None) -> None:
        left, right = a.roster.context, b.roster.context
        x, y = left.scope, right.scope
        _require(
            x.serving_scope == y.serving_scope,
            "scope_mismatch",
            b.path + ".context.scope.serving_scope",
        )
        if (x.start, x.end) == (y.start, y.end):
            _require(assignment is not None, "live_assignment_required", "live_assignment")
            _require(
                left.subject.release != right.subject.release
                and assignment == (left.subject.release, right.subject.release),
                "live_assignment_mismatch",
                "live_assignment",
            )
        else:
            _require(assignment is None, "live_assignment_mismatch", "live_assignment")
            _require(
                x.end is not None and y.start is not None and x.end <= y.start,
                "window_order",
                b.path + ".context.scope.start",
            )
        groups = {r.group_id for r in a.roster.rows}
        for i, row in enumerate(b.roster.rows):
            _require(row.group_id not in groups, "shared_group", f"{b.path}.rows[{i}].group_id")

    def bind(self, slot: _Slot, sample: MetricSampleV1, path: str) -> _BoundSample:
        m = sample.manifest
        _require(m.purpose == _ROLES[slot.role][3], "purpose_mismatch", path + ".manifest.purpose")
        _match(
            m.context, slot.roster.context, _SAMPLE, "context_mismatch", path + ".manifest.context"
        )
        rows = m._intake.rows
        _require(len(rows) == len(slot.roster.rows), "roster_mismatch", path + ".manifest.roster")
        for i, (actual, planned) in enumerate(zip(rows, slot.roster.rows, strict=True)):
            _match(actual, planned, _ROW, "roster_mismatch", f"{path}.manifest.roster[{i}]")
        bound = _BoundSample(
            sample, self.cells[slot.path], _ROLES[slot.role][2], self.origins, slot.arm
        )
        self.origins.observe(bound, path)
        return bound


def _exclusions(rosters: list[MetricRosterV1 | _Planned]) -> tuple[set[str], set[str]]:
    rows = [row for r in rosters for row in r.rows]
    return (
        {r.trial.case_key for r in rows if r.trial},
        {r.group_id for r in rows},
    )


def _isolate(slot: _Slot, cases: set[str], groups: set[str]) -> None:
    for i, row in enumerate(slot.roster.rows):
        if row.trial:
            _require(
                row.trial.case_key not in cases,
                "partition_overlap",
                f"{slot.path}.rows[{i}].trial.case_key",
            )
        _require(row.group_id not in groups, "partition_overlap", f"{slot.path}.rows[{i}].group_id")
