"""Usage: python receiver.py < frame.json. Input is totals and a framed bit string."""
from fractions import Fraction
from itertools import combinations
import json
import sys

from selector import endpoint, policy


def intervals(n, totals):
    pairs = list(combinations(range(len(totals)), 2))
    m = len(pairs)
    cuts = [Fraction(1, 20 * (m - k + 1)) for k in range(1, m + 1)]
    def bucket(p):
        return next((k for k, t in enumerate(cuts, 1) if p <= t), m + 1)
    lo, hi = zip(*[(bucket(a), bucket(b)) for a, b in
                   [endpoint({"n": n, "totals": (totals[i], totals[j])}, "integer")
                    for i, j in pairs]])
    return list(lo), list(hi), cuts


def receive(frame):
    if set(frame) != {"item_count", "ordered_totals", "bit_count", "packed_hex"}:
        raise ValueError("unexpected frame fields")
    n, totals, size = frame["item_count"], frame["ordered_totals"], frame["bit_count"]
    if type(n) is not int or n < 1 or not isinstance(totals, list) or len(totals) < 2:
        raise ValueError("invalid panel")
    if any(type(a) is not int or not 0 <= a <= n for a in totals):
        raise ValueError("invalid total")
    if type(size) is not int or size < 0:
        raise ValueError("invalid bit count")
    packed = bytes.fromhex(frame["packed_hex"])
    if len(packed) != (size + 7) // 8:
        raise ValueError("invalid frame length")
    bits = "".join(f"{v:08b}" for v in packed)
    if "1" in bits[size:]:
        raise ValueError("nonzero padding")
    lo, hi, _ = intervals(n, totals)
    cursor = 0
    def answer(i, k):
        nonlocal cursor
        if cursor == size:
            raise ValueError("truncated answer stream")
        cursor += 1
        return bits[cursor - 1] == "1"
    chosen, trace, _ = policy(lo, hi, answer, "next")
    if cursor != size:
        raise ValueError("trailing answer stream")
    return {"rejected_pairs": sorted(chosen), "addresses": [[i, k] for i, k, _ in trace],
            "answers": cursor}


if __name__ == "__main__":
    try:
        print(json.dumps(receive(json.load(sys.stdin))))
    except ValueError as error:
        sys.exit(str(error))
