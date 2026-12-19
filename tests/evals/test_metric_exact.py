"""Independent arithmetic oracles and public replay contracts."""

from fractions import Fraction as F
from itertools import product
from math import comb

import pytest

from cayu.evals import metric_exact as m


@pytest.mark.parametrize("n", range(1, 10))
def test_adjacent_grid_points_certify_each_binomial_tail(n):
    for k, q, places in product(range(n + 1), (F(1, 80), F(1, 10), F(1, 4)), (1, 3)):
        step = F(1, 10**places)
        lo, hi = m._bounds(k, n, q, places)
        for count, bound in ((k, lo), (n - k, 1 - hi)):
            if count == 0:
                assert bound == 0
                continue

            def tail(x, count=count):
                return sum(comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(count, n + 1))

            assert tail(bound) <= q < tail(bound + step)


@pytest.mark.parametrize(
    "counts,lower,upper",
    [
        ((10, 0, 10), "0.290390024296", "1"),
        ((10, 0, 200), "-0.000023225175", "0.096255799450"),
        ((8, 4, 100), "-0.077854417041", "0.153655811118"),
        ((0, 0, 2), "-0.888196601126", "0.888196601126"),
    ],
)
def test_design_pairs_and_reversal(counts, lower, upper):
    w, loss, n = counts
    assert m._difference(w, n, loss, n, F(1, 80), 12) == (F(w - loss, n), F(lower), F(upper))
    assert m._difference(loss, n, w, n, F(1, 80), 12) == (F(loss - w, n), -F(upper), -F(lower))


def test_independent_live():
    assert m._difference(84, 100, 80, 100, F(1, 80), 12) == (
        F(1, 25),
        F("-0.141452368210"),
        F("0.218207501093"),
    )


def test_gate_table_at_every_equality():
    for a, b, c in product(range(3), repeat=3):
        lo, hi = sorted((F(a), F(b)))
        for minimum, upper in ((False, False), (True, False), (False, True)):
            g = m._gate(((lo + hi) / 2, lo, hi), 1, F(c), minimum=minimum, upper=upper)
            answers = [x <= c if upper else x > c if minimum else x >= c for x in (lo, hi)]
            assert g.status == (
                "pass" if all(answers) else "fail" if not any(answers) else "inconclusive"
            )


def test_missing_extremes_cover_every_completion_in_either_direction():
    from cayu.evals.metric_comparison import _cell

    for bits in product((0, 1, None), repeat=4):

        def value(values):
            return _cell(values[:2], values[2:], True, F(1, 80), 3)

        def fill(x, y, bits=bits):
            return value([v if v is not None else x if i < 2 else y for i, v in enumerate(bits)])

        low, high = fill(0, 1)[1], fill(1, 0)[2]
        for choices in product((0, 1), repeat=bits.count(None)):
            it = iter(choices)
            _, a, b = value([v if v is not None else next(it) for v in bits])
            assert low <= a <= b <= high


def test_fixed_mix_weights_do_not_follow_observed_traffic():
    from cayu.evals.metric_comparison import _cell, _mix

    for a, b in product(range(1, 5), repeat=2):
        cells = [_cell([i] * n, [], False, F(1, 80), 12) for i, n in enumerate((a, b))]
        assert _mix(zip((F(3, 4), F(1, 4)), cells, strict=True))[0] == F(1, 4)


def oracle(k, n, q):
    # Direct sums on the integer grid, independent of the shorter-tail recurrence.
    size = 10**12

    def left(count):
        if not count:
            return F(0)
        low, high = 0, size
        while high - low > 1:
            x = (low + high) // 2
            mass = sum(comb(n, i) * x**i * (size - x) ** (n - i) for i in range(count, n + 1))
            if F(mass, size**n) <= q:
                low = x
            else:
                high = x
        return F(low, size)

    return left(k), 1 - left(n - k)
