"""A binary-score-table counterexample for the first-cutoff policy."""
from bisect import bisect_left
from fractions import Fraction

from guard import guarded  # Adds the parent directory to the import path.
from check import endpoint, independently_verify, p, policy

DISCORDANTS = [
    2550, 1950, 1710, 1570, 1478, 1408, 1354, 1310, 1274, 1244,
    1218, 1194, 1174, 1154, 1138, 1122, 1108, 1096, 1084, 1072,
    1062, 1052, 1044, 1034, 1026, 1020, 1012, 1004, 998, 992,
    986, 980, 974, 970, 964, 960, 954, 950, 946, 942,
]


def main():
    n, a, b = 5000, 2550, 2450
    m = len(DISCORDANTS)
    anchor = (1 << a) - 1
    cutoffs = [Fraction(1, 20 * rank) for rank in range(m, 0, -1)]

    def bin_of(value):
        return bisect_left(cutoffs, value) + 1

    truth = []
    for target in DISCORDANTS:
        overlap = (a + b - target) // 2
        column = ((1 << overlap) - 1) | (((1 << (b - overlap)) - 1) << a)
        assert anchor.bit_count() == a and column.bit_count() == b
        assert column.bit_length() <= n
        assert (anchor ^ column).bit_count() == target
        n10 = (anchor & ~column).bit_count()
        n01 = (column & ~anchor).bit_count()
        truth.append(bin_of(p(n10 + n01, abs(n10 - n01))))

    lb, ub = map(bin_of, endpoint({"n": n, "totals": [a, b]}, "integer"))
    assert (lb, ub) == (1, m + 1)
    assert truth == list(range(m, 0, -1))
    lo, hi = [lb] * m, [ub] * m
    wanted = set(range(m))

    def frontier(l, h, ask):
        return policy(l, h, ask, "next")

    def midpoint(l, h, ask):
        return guarded(l, h, ask, frontier_budget=0)

    cases = [
        ("first cutoff, adverse order", frontier, truth, 820),
        ("midpoint, adverse order", midpoint, truth, 218),
        ("guard, adverse order", guarded, truth, 251),
        ("first cutoff, reversed order", frontier, truth[::-1], 40),
    ]
    for name, method, bins, count in cases:
        verdict, trace, _ = method(lo, hi, lambda i, k: bins[i] <= k)
        independently_verify(lo, hi, trace, bins, verdict)
        assert verdict == wanted and len(trace) == count
        print(f"{name}: {len(trace)} answers; {len(verdict)} rejections")

    # One yes per column suffices. It is also necessary to query each column:
    # changing an unqueried column to the minimum overlap keeps the score
    # and gives bin m + 1, without affecting any other anchor comparison.
    independently_verify(lo, hi, [(i, k, True) for i, k in enumerate(truth)], truth, wanted)
    low_overlap = max(0, a + b - n)
    other = ((1 << low_overlap) - 1) | (((1 << (b - low_overlap)) - 1) << a)
    assert other.bit_length() <= n and other.bit_count() == b
    assert bin_of(p((anchor ^ other).bit_count(), a - b)) == m + 1


if __name__ == "__main__":
    main()
