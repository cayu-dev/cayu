"""Compile the objectives and optional metric terms into a local catalog."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from cayu.evals.corpus import _content_revision, _PortableModel, _SchemaV1PortableModel
from cayu.evals.metrics import _BUILTIN_UNITS, CustomMetricV1, metric_measurement_fingerprint
from cayu.evals.objectives import ProjectImprovementDeclaration, ProjectObjectivesV1


def metric_objective_fingerprint(metric: CustomMetricV1, objectives: ProjectObjectivesV1) -> str:
    """Bind a comparison to its measurement, baseline reference and suite floor."""
    metric = CustomMetricV1.model_validate(metric)
    objectives = ProjectObjectivesV1.model_validate(objectives)
    return _objective(
        metric,
        metric_measurement_fingerprint(metric),
        objectives.model_dump(mode="json")["correctness_floor"],
    )


def _objective(metric: CustomMetricV1, measurement: str, floor: list[Any]) -> str:
    return _content_revision(
        {
            "schema_version": 1,
            "purpose": "metric_objective",
            "measurement_fingerprint": measurement,
            "objective": metric.model_dump(
                mode="json", include={"baseline", "target", "minimum_gain", "decision"}
            ),
            "correctness_floor": floor,
        },
        "metric objective",
    )


class BuiltinMetricRowV1(_PortableModel):
    id: Literal["correctness", "cost", "time", "attention"]
    direction: Literal["maximize", "minimize"]
    unit: str
    currency: str | None = Field(default=None, exclude_if=lambda v: v is None)
    target: str | int | None
    suite_floor: bool = Field(default=False, exclude_if=lambda v: not v)


class CustomMetricRowV1(_PortableModel):
    id: str
    display_name: str
    meaning: str
    unit: str
    currency: str | None = Field(default=None, exclude_if=lambda v: v is None)
    direction: str
    target: str
    minimum_gain: str
    baseline: dict[str, str]
    source: dict[str, str]
    measurement_fingerprint: str
    objective_fingerprint: str
    authority: Literal["pending"]


class MetricCatalogV1(_SchemaV1PortableModel):
    """Declared targets. No local row carries a measured value or a trusted verdict."""

    declaration_fingerprint: str
    metrics: tuple[BuiltinMetricRowV1 | CustomMetricRowV1, ...]


def project_metric_catalog(declaration: ProjectImprovementDeclaration) -> MetricCatalogV1:
    targets = declaration.objectives.targets
    cost = targets.cost_per_verified_completion
    document = declaration.metrics
    rows: list[BuiltinMetricRowV1 | CustomMetricRowV1] = [
        BuiltinMetricRowV1(
            id="correctness",
            direction="maximize",
            unit=_BUILTIN_UNITS["correctness"],
            suite_floor=True,
            target=document.correctness_target if document else None,
        ),
        BuiltinMetricRowV1(
            id="cost",
            direction="minimize",
            unit=_BUILTIN_UNITS["cost"],
            currency=cost.currency if cost else None,
            target=cost.amount if cost else None,
        ),
        BuiltinMetricRowV1(
            id="time",
            direction="minimize",
            unit=_BUILTIN_UNITS["time"],
            target=targets.seconds_per_verified_completion,
        ),
        BuiltinMetricRowV1(
            id="attention",
            direction="minimize",
            unit=_BUILTIN_UNITS["attention"],
            target=targets.human_attention_requests_per_verified_completion,
        ),
    ]
    if document:
        floor = ProjectObjectivesV1.model_validate(declaration.objectives).model_dump(mode="json")[
            "correctness_floor"
        ]
        for metric in document.metrics:
            measurement = metric_measurement_fingerprint(metric)
            rows.append(
                CustomMetricRowV1(
                    id=metric.id,
                    display_name=metric.display_name,
                    meaning=metric.meaning,
                    unit=metric.unit,
                    currency=metric.currency,
                    direction=metric.direction,
                    target=metric.target,
                    minimum_gain=metric.minimum_gain,
                    baseline=metric.baseline.model_dump(mode="json"),
                    source=metric.source.model_dump(
                        mode="json",
                        include={"kind", "binding", "revision", "check", "scorer", "connection"},
                    ),
                    measurement_fingerprint=measurement,
                    objective_fingerprint=_objective(metric, measurement, floor),
                    authority="pending",
                )
            )
    return MetricCatalogV1(
        declaration_fingerprint=declaration.declaration_fingerprint, metrics=tuple(rows)
    )


def pending_host_checks(declaration: ProjectImprovementDeclaration | None) -> list[dict[str, Any]]:
    """List outstanding proofs without consulting the project or any service."""
    if declaration is not None and declaration.metrics is None:
        return []
    checks = []
    entries = declaration.metrics.metrics if declaration and declaration.metrics else (None,)
    for metric in entries:
        required = {
            "binding_authority": "Resolve the approved binding, implementation and reference revisions.",
            "writer_independence": "Verify that the Agent, its tools, delegates and candidate cannot change eligibility, evidence, verdicts or measuring code.",
            "trial_live_parity": "Verify independent trial and live observers, equivalent scoring and trials that distinguish actions without live effects.",
            "baseline_verification": "Verify the closed baseline, measurement fingerprint and independent evidence.",
            "qualification_and_approval": "Qualify the scorer and obtain operator approval for the comparison and spend.",
        }
        if metric is not None and metric.source.kind == "host_scorer":
            required["scorer_isolation"] = (
                "Verify independent review, locked dependencies, bounded inputs and process isolation."
            )
        if metric is not None and metric.source.kind == "connection":
            required["connection_authority"] = (
                "Verify approved read scope, ownership, effective writers, lineage and immutable event identity."
            )
        checks.extend(
            {"metric_id": metric.id if metric else None, "code": code, "message": message}
            for code, message in required.items()
        )
    return checks
