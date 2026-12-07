"""Two exact counterexamples; no archive inputs or third-party dependencies."""
from fractions import Fraction
from itertools import combinations, product
from math import comb


def holm(p_values):
    """Exact two-sided decisions at family alpha=1/20."""
    rejected = set()
    for j, (name, value) in enumerate(sorted(p_values.items(), key=lambda x: (x[1], x[0]))):
        if value * (len(p_values) - j) > Fraction(1, 20):
            break
        rejected.add(name)
    return rejected


def discordance(left, right):
    return len(left - right), len(right - left)


def mcnemar(b, c):
    tail = sum(comb(b + c, i) for i in range(min(b, c) + 1))
    return min(Fraction(1), Fraction(2 * tail, 1 << (b + c)))


def triangle_completion(n, a, b, c, ab_overlap, ac_overlap):
    """Range of attainable BC overlaps, conditional on AB and AC."""
    u, v = ab_overlap, ac_overlap
    lo = max(0, u + v - a) + max(0, b - u + c - v - (n - a))
    hi = min(u, v) + min(b - u, c - v)
    return range(lo, hi + 1)


def provenance_example():
    items = tuple(range(1, 21))
    actual_a = frozenset(range(1, 9)) | frozenset(range(14, 19))
    spliced_a = frozenset(range(1, 13)) | {19}
    b = frozenset(range(1, 14))
    c = frozenset(range(14, 19))
    assert all(x <= set(items) for x in (actual_a, spliced_a, b, c))
    assert len(actual_a) == len(spliced_a) == len(b) == 13 and len(c) == 5
    # The two records silently use different vectors for A, with matching item IDs.
    ab = discordance(spliced_a, b)
    ac = discordance(actual_a, c)
    assert (ab, ac) == ((1, 1), (8, 0))
    # The coherent twin has A'=spliced_a and C' within both A' and B.
    coherent_c = frozenset(range(1, 6))
    assert discordance(spliced_a, coherent_c) == ac
    asserted = {
        frozenset(holm({"AB": mcnemar(*ab), "AC": mcnemar(*ac),
                        "BC": mcnemar(len(b) - w, len(c) - w)}))
        for w in triangle_completion(len(items), len(actual_a), len(b), len(c),
                                     len(spliced_a & b), len(actual_a & c))
    }
    assert asserted == {frozenset({"AC", "BC"})}
    actual = {name: mcnemar(*discordance(x, y))
              for name, x, y in (("AB", actual_a, b), ("AC", actual_a, c), ("BC", b, c))}
    assert holm(actual) == {"AC"}
    # Use exact keyed vectors in this fixture, not a claim of cryptographic proof.
    vector = lambda successes: tuple((item, int(item in successes)) for item in items)
    assert vector(spliced_a) != vector(actual_a)
    assert vector(spliced_a) == vector(frozenset(reversed(sorted(spliced_a))))
    print("run identity: unchecked splice falsely rejects BC; keyed vectors disagree")


def weighted_example():
    # Each row: p-value lower, truth, upper (in thousandths), disclosure cost.
    fixture = {"A": (5, 9, 15, 1), "B": (5, 15, 22, 1), "C": (5, 11, 22, 10),
               "D": (9, 9, 9, 1), "E": (700, 700, 700, 1)}
    truth = holm({key: Fraction(row[1], 1000) for key, row in fixture.items()})
    assert truth == {"A", "B", "C", "D"}
    certificates = []
    for size in range(len(fixture) + 1):
        for subset in combinations(fixture, size):
            choices = [(row[1],) if key in subset else (row[0], row[2])
                       for key, row in fixture.items()]
            # Holm monotonicity makes rectangle extrema sufficient; check every corner.
            if all(holm(dict(zip(fixture, (Fraction(p, 1000) for p in corner)))) == truth
                   for corner in product(*choices)):
                certificates.append((size, sum(fixture[key][3] for key in subset), subset))
    assert [entry for entry in certificates if entry[0] == 1] == [(1, 10, ("C",))]
    assert min(certificates) == (1, 10, ("C",))
    assert min(certificates, key=lambda entry: (entry[1], entry[0])) == (2, 2, ("A", "B"))
    print("weighted disclosure: fewest records = 1 (cost 10); minimum cost = 2 (2 records)")


if __name__ == "__main__":
    provenance_example()
    weighted_example()
