"""Fixed-grid exact binomial inference for independent binary groups."""

from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field

from cayu.evals._objective_fields import _MAX_ENTRIES
from cayu.evals.metric_evidence import (
    _batch_digest,
    _Digest,
    _Id,
    _Name,
    _public,
    _Record,
    _Root,
    _wire,
)
from cayu.evals.metric_reduction import MetricValueV1
from cayu.evals.metrics import _Exact, _fraction, _Natural

_Unit = Annotated[_Exact, AfterValidator(_fraction)]
_Positive = Annotated[_Natural, Field(gt=0)]
_Method = Literal["exact_binary_v1"]
_Triple = tuple[F, F, F]
_value = MetricValueV1._exact


class _AnalysisRecord(_Record):
    @classmethod
    def _diagnostic_root(cls) -> type[Self]:
        return cls


class _Document(_Root, _AnalysisRecord):
    @property
    def digest(self) -> str:
        return _batch_digest("metric_analysis", self.model_dump(mode="json"))

    @_public
    def to_json(self) -> bytes:
        return _wire(type(self).model_validate(self))


class _Output(_Document):
    provenance: Literal["local_unverified"]
    proof_digest: _Digest


class MetricIntervalV1(_AnalysisRecord):
    unit: _Name
    method: _Method
    provenance: Literal["local_unverified"]
    estimate: MetricValueV1 | None
    lower: MetricValueV1
    upper: MetricValueV1
    groups: _Natural


class MetricGateV1(_AnalysisRecord):
    provenance: Literal["local_unverified"] = "local_unverified"
    status: Literal["pass", "fail", "inconclusive", "abstained", "blocked"]
    reason: _Id
    message: _Name | None = None
    interval: MetricIntervalV1 | None = None


def _lower(k: int, n: int, q: F, scale: int) -> int:
    """Largest grid point whose increasing upper tail is at most q."""
    if not k:
        return 0
    left, right = 0, scale
    total = scale**n
    # Sum the shorter tail by adjacent binomial terms, with a common denominator.
    reverse = k <= n - k
    steps = k - 1 if reverse else n - k
    while right - left > 1:
        x = (left + right) // 2
        a, b = (scale - x, x) if reverse else (x, scale - x)
        term = mass = a**n
        for i in range(steps):
            term = term * (n - i) * b // ((i + 1) * a)
            mass += term
        tail = total - mass if reverse else mass
        if tail * q.denominator <= total * q.numerator:
            left = x
        else:
            right = x
    return left


@lru_cache(maxsize=_MAX_ENTRIES**2)
def _bounds(k: int, n: int, q: F, places: int) -> tuple[F, F]:
    scale = 10**places
    return F(_lower(k, n, q, scale), scale), 1 - F(_lower(n - k, n, q, scale), scale)


def _difference(w: int, n: int, loss: int, m: int, q: F, places: int) -> _Triple:
    a, b = _bounds(w, n, q, places)
    c, d = _bounds(loss, m, q, places)
    return F(w, n) - F(loss, m), a - d, b - c


def _gate(
    bounds: _Triple,
    groups: int,
    threshold: F,
    *,
    unit: str = "fraction",
    minimum: bool = False,
    upper: bool = False,
    missing: bool = False,
) -> MetricGateV1:
    x, lo, hi = bounds
    interval = MetricIntervalV1(
        method="exact_binary_v1",
        unit=unit,
        provenance="local_unverified",
        groups=groups,
        estimate=None if missing else _value(x),
        lower=_value(lo),
        upper=_value(hi),
    )
    if upper:
        passed, failed = hi <= threshold, lo > threshold
    elif minimum:
        passed, failed = lo > threshold, hi <= threshold
    else:
        passed, failed = lo >= threshold, hi < threshold
    if passed:
        return MetricGateV1(status="pass", reason="threshold_met", interval=interval)
    if failed:
        return MetricGateV1(status="fail", reason="threshold_missed", interval=interval)
    return MetricGateV1(status="inconclusive", reason="threshold_overlap", interval=interval)
