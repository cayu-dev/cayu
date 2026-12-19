"""Generate collisions at the boundary between intake and inference."""

from functools import cache
from itertools import permutations, product

import pytest
import test_metric_evidence as t
from test_metric_comparison import change, check_error, check_gate, protocol
from test_metric_timeline import admit, design, positions

from cayu import evals as ev
from cayu.evals.metric_binding import _BoundSample, _Origins, _Owner, _Slot
from cayu.evals.metric_comparison import _assess


@pytest.mark.parametrize("source,scope", product((*t.SOURCES, "correctness"), t.SCOPES))
def test_no_copy_adds_an_independent_observation(source, scope):
    # Stream rows through the same owner index as replay. Isolate this law
    # from earlier schedule, pairing and partition checks, which can reject
    # an invalid history before the owner index sees it.
    trial = scope == "trial"
    builtin = source == "correctness"
    profile = design(
        "candidate",
        "sealed" if trial else None,
        10,
        kind="correctness" if builtin else "binary_per_unit",
        source="named_check" if builtin else source,
        accounts=not builtin,
        window=None if trial else (0, 1),
    )
    ctx = admit(profile, positions(1, "x"), 0).context
    terms = ev.MetricProtocolV1(**protocol(ctx))
    local = trial and source != "connection"

    @cache
    def capture(unit, event, work, schedule, case, group, receipt=None):
        row = t.admission(ctx, 0)
        if trial:
            row = change(
                row,
                trial=change(row.trial, case_key=f"case-{case}", scheduled_id=f"run-{schedule}"),
            )
        row = change(row, unit_id=f"item-{unit}", work_id=f"work-{work}", group_id=f"group-{group}")
        roster = ev.MetricRosterV1.freeze(ctx, [row])
        event_id = f"event-{event}"
        if builtin:
            outcome = t.outcome(1)
            for kind in ("attempts", "requests"):
                serial = 0 if receipt == kind else event
                # Keep the receipt axis independent even when event ids collide.
                prefix = "extra" if receipt is not None and kind != receipt else "original"
                outcome[kind][0]["id"] = f"{prefix}-{kind}-{serial}"
            observation = t.capture(ctx, row, source_event_id=event_id, view=None, outcome=outcome)
            grade = ev.score_metric_unit(ctx, row, observation, judgment_revision=t.REV)
        else:
            view = dict(question=row.unit_id, account=row.group_id, proposal="answer", closed=True)
            if source == "connection":
                view["event"] = event_id
            grade = t.grade(ctx, row, source_event_id=event_id, view=view)
        return roster, t.sample(ctx, [row], [grade])

    def register(index, record, role, partition, cell, arm=0):
        roster, sample = record
        cells = dict.fromkeys(roster._index.by_key, cell)
        index.admit(_Slot(role, partition, roster, arm), cells)
        bound = _BoundSample(sample, cells, partition, index, arm)
        index.observe(bound, partition)
        return bound

    # Nine independent controls and one row which may collide with a later
    # position. Change case and schedule independently of the source facts.
    ten = [capture(i, i, i, i, i, i) for i in range(10)]
    relations = ("within", "disjoint", "separate", "reserved")
    if trial:
        relations += ("profile", "candidate", "seed", "guard")
    receipts = ("fresh", "attempts", "requests") if builtin else (None,)
    for relation, changes, receipt in product(relations, product((0, 1), repeat=7), receipts):
        u, e, w, s, c, g, z = changes
        record = capture(10 * u, 10 * e, 10 * w, 10 * s, 10 * c, 10 * g, receipt)
        first_role, first = ("reference", "panel") if trial else ("previous", "previous")
        if relation in ("candidate", "seed", "guard"):
            first_role, first = "objective", "sealed"
        index = _Origins()
        for predecessor in ten:
            register(index, predecessor, first_role, first, "all")
        if relation == "separate":
            index = _Origins()
        reserved = relation == "reserved"
        if reserved:
            # Reserve just the citations to exercise their independent check.
            index = _Origins(events=index.observed)
        other = relation == "disjoint"
        role, partition = first_role, first
        if other:
            role, partition = ("baseline", "baseline") if trial else ("new", "new")
        elif relation == "profile":
            role = "stronger"
        elif relation == "guard":
            role = "guard"
        arm = {"candidate": 1, "seed": 2, "profile": 1}.get(relation, 0)
        cell = "other" if z else "all"

        def replay(index=index, record=record, role=role, partition=partition, cell=cell, arm=arm):
            return register(index, record, role, partition, cell, arm)

        same_unit = not u and (source == "connection" or trial or not w)
        conflict = not reserved and same_unit and (g or z or other)
        second_owner = reserved or not same_unit or other or arm or (trial and s)
        multiple = not e and second_owner
        reused = receipt in ("attempts", "requests") and second_owner
        if relation == "separate" or not (conflict or multiple or reused):
            replay()
            assert not index.ambiguous
        elif conflict and not local:
            if g or z:
                field = "group_id" if g else "stratum"
                check_error("assignment_mismatch", f"{partition}.rows[0].{field}", replay)
            else:
                check_error("shared_unit", f"{partition}.rows[0].unit_id", replay)
        elif multiple and not local:
            check_error(
                "event_reused", f"{partition}.contributions[0].evidence.source_event_id", replay
            )
        elif reused:
            check_error(
                "evidence_conflict", f"{partition}.contributions[0].evidence.outcome", replay
            )
        else:
            bound = replay()
            assert index.ambiguous == ({partition} if reserved else {first, partition})
            check_gate(_assess(terms, [bound], "maximize", "0"), "abstained", "ambiguous_origin")


def test_local_event_name_never_hides_a_fixed_collision():
    for order in permutations(("local", "fixed", "fixed")):
        index = _Origins()

        def claim(i, order=order, index=index):
            index._claim(
                ("event", order[i]),
                _Owner("sealed", "question", run=(i, "run")),
                "row",
                kind="event",
            )

        last = max(i for i, scope in enumerate(order) if scope == "fixed")
        for i in range(last):
            claim(i)
        if last == 2:
            assert index.ambiguous == {"sealed"}
        check_error(
            "event_reused", "row.source_event_id", lambda last=last, claim=claim: claim(last)
        )


def test_trial_receipts_stay_fixed_in_pilot_and_panel_exclusions():
    from test_metric_qualification import qualification

    plan, evidence = qualification(correct=True)
    proof = ev.qualify_metric(plan, evidence).commitment(plan, evidence)
    reserved = set()
    for sample in (evidence.baseline, evidence.reference, evidence.stronger):
        citations = ev.MetricRosterV1.source_events(sample)
        # One local trial event and one fixed attempt per observation.
        assert len(citations) == 2 * len(sample.contributions)
        assert sum(tag == "fixed" for _, tag in citations) == len(sample.contributions)
        assert reserved.isdisjoint(citations)
        reserved.update(citations)
    assert reserved == set(proof.events)
