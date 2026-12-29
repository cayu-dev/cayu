"""Faults the Runtime does not survive yet, each mapped to the defect it reproduces.

The exhaustive tests accept exactly these violations and nothing else. Every entry
also has a strict ``xfail`` test that injects at its first point only, so it
reports XPASS once a fix lands; then delete the entry (and any sibling entries
of the same finding that pass too). ``README.md`` describes each finding.

Entries were recorded by running every scenario and fault at every point; points
are labels from :func:`tests.fault_injection.explore.injection_points`. Each entry
lists the invariants its points break and the stage each is found at, so a known
defect in the live process doesn't excuse a new one after recovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.fault_injection.explore import Violation
    from tests.fault_injection.harness import FaultKind


# Each finding's summary of the defect it reproduces.
FINDINGS: dict[str, str] = {}


@dataclass(frozen=True)
class KnownFailure:
    finding: str
    scenario: str
    fault: FaultKind
    # The (invariant, stage) pairs every one of the points produces.
    violations: frozenset[tuple[str, str]]
    points: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.finding}[{self.scenario}-{self.fault.value}@{self.points[0]}]"

    @property
    def reason(self) -> str:
        return FINDINGS[self.finding]

    def matches(self, violation: Violation) -> bool:
        return (
            violation.scenario == self.scenario
            and violation.fault is self.fault
            and (violation.invariant, violation.stage) in self.violations
            and violation.point in self.points
        )


KNOWN_FAILURES: tuple[KnownFailure, ...] = ()


def is_known(violation: Violation) -> bool:
    return any(known.matches(violation) for known in KNOWN_FAILURES)
