"""Plan the next paired McNemar/Holm audit question for a declared matched panel."""
from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
import argparse
import hashlib
import re
import json
import sys


@lru_cache(maxsize=16384)
def exact_p(distance, gap):
    k = (distance - gap) // 2
    term = comb(distance, k)
    tail = term
    for j in range(k, 0, -1):
        term = term * j // (distance - j + 1)
        tail += term
    return min(Fraction(1), Fraction(2 * tail, 1 << distance))


def holm_bins(bins):
    selected = set()
    for rank, i in enumerate(sorted(range(len(bins)), key=lambda j: (bins[j], j)), 1):
        if bins[i] > rank:
            break
        selected.add(i)
    return selected


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bind_panel(provenance, totals, n):
    if provenance is None:
        return None
    require(type(provenance) is dict and set(provenance) ==
            {"dataset_split", "item_manifest_sha256", "scorer_version", "runs"},
            "provenance requires dataset_split, item_manifest_sha256, scorer_version and runs")

    def label(value):
        return type(value) is str and value == value.strip() and 0 < len(value) <= 400 and value.isprintable()

    require(label(provenance["dataset_split"]) and label(provenance["scorer_version"]),
            "provide a dataset/split and a scorer version")
    digest = provenance["item_manifest_sha256"]
    require(type(digest) is str and re.fullmatch(r"[a-f0-9]{64}", digest) is not None,
            "item_manifest_sha256 must identify the same item-key manifest for all runs")
    runs = provenance["runs"]
    require(type(runs) is dict and set(runs) == set(totals) and all(label(v) for v in runs.values()),
            "provide a stable run ID for each named model")
    canonical = json.dumps(
        ["exact paired McNemar/Holm alpha=.05, panel binding v1", n, totals, provenance],
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def plan(doc):
    require(type(doc) is dict and set(doc) <= {"item_count", "totals", "matched_panel", "answers", "provenance"},
            "expected item_count, totals, matched_panel, and optional provenance and answers")
    require(doc.get("matched_panel") is True,
            "confirm matching item keys, prompts, scoring rules and binary scoring before planning")
    n, totals = doc.get("item_count"), doc.get("totals")
    require(type(n) is int and 1 <= n <= 2000, "item_count must be an integer from 1 to 2000")
    require(type(totals) is dict and 2 <= len(totals) <= 16, "provide 2 to 16 named models")
    require(all(type(k) is str and k.strip() and type(v) is int and 0 <= v <= n for k, v in totals.items()),
            "model labels must be nonempty and totals exact integers between 0 and item_count")
    answers = doc.get("answers", [])
    require(type(answers) is list, "answers must be an array")
    provenance = doc.get("provenance")
    panel_id = bind_panel(provenance, totals, n)
    require(not answers or panel_id is not None, "attach exact panel provenance before accepting any answers")
    names = sorted(totals)
    pairs = list(combinations(names, 2))
    index = {x: j for j, x in enumerate(pairs)}
    triangles = [[index[x] for x in combinations(abc, 2)] for abc in combinations(names, 3)]
    m = len(pairs)
    cuts = [Fraction(1, 20 * (m - k + 1)) for k in range(1, m + 1)]
    lower = [abs(totals[a] - totals[b]) for a, b in pairs]
    upper = [min(totals[a] + totals[b], 2*n - totals[a] - totals[b]) for a, b in pairs]
    gaps = lower.copy()

    def tighten(i, lo, hi):
        lo, hi = max(lower[i], lo), min(upper[i], hi)
        lo += (gaps[i]-lo) % 2
        hi -= (hi-gaps[i]) % 2
        require(lo <= hi, "inconsistent answers or totals under necessary panel constraints")
        changed = (lower[i], upper[i]) != (lo, hi)
        lower[i], upper[i] = lo, hi
        return changed

    def close():
        changed = True
        while changed:
            changed = False
            for a,b,c in triangles:
                for i,j,k in ((a,b,c),(b,a,c),(c,a,b)):
                    changed |= tighten(i, max(lower[j]-upper[k], lower[k]-upper[j]),
                                       min(upper[j]+upper[k], 2*n-lower[j]-lower[k]))

    def bucket(i, d):
        return bisect_left(cuts, exact_p(d, gaps[i])) + 1

    for pos in range(len(answers)+1):
        close()
        lo = [bucket(i,d) for i,d in enumerate(lower)]
        hi = [bucket(i,d) for i,d in enumerate(upper)]
        sure, optimistic = holm_bins(hi), holm_bins(lo)
        pool = optimistic - sure
        question = None
        if pool:
            k = len(sure)+1
            eligible = [i for i in pool if lo[i] <= k < hi[i]]
            if eligible:
                i = min(eligible, key=lambda j: (lo[j],hi[j],j))
            else:
                i = min(j for j in pool if lo[j] < hi[j])
                k = lo[i]
            question = {"pair": list(pairs[i]), "p_at_most": str(cuts[k-1]), "panel_id": panel_id}

        if pos == len(answers):
            groups = {
                "reject": [list(pairs[j]) for j in sorted(sure)],
                "unresolved": [list(pairs[j]) for j in sorted(pool)],
                "retain": [list(pairs[j]) for j in range(m) if j not in optimistic],
            }
            owner_question = None
            if question is not None:
                a, b = sorted(pairs[i], key=lambda name: (totals[name], name))
                max_yes = max(d for d in range(lower[i], upper[i] + 1, 2) if bucket(i, d) <= k)
                limit = (max_yes - gaps[i]) // 2
                if panel_id:
                    owner_question = (
                        f"For {provenance['dataset_split']} (item-manifest SHA-256 "
                        f"{provenance['item_manifest_sha256']}, scorer {provenance['scorer_version']}), "
                        f"compare {a} ({provenance['runs'][a]}) and {b} ({provenance['runs'][b]}) "
                        f"on those same {n} items. Did {a} get at most {limit} right that {b} missed? "
                        f"This is the exact paired test question p <= {cuts[k-1]} under the current evidence. "
                        f"Please confirm the item set, scorer and both run IDs and echo panel ID {panel_id} "
                        "with your answer. If any reference differs or cannot be checked, say cannot verify."
                    )
            return dict(
                comparisons=m, answered=pos, complete=not pool, **groups,
                panel_id=panel_id, next_question=question, ask_the_data_owner=owner_question,
                provenance_needed_for_reply=bool(question is not None and panel_id is None),
            )
        require(question is not None, "more answers supplied than needed")
        answer = answers[pos]
        require(type(answer) is dict and set(answer) == {"pair","p_at_most","panel_id","yes"} and
                type(answer["yes"]) is bool and
                all(answer[j] == value for j,value in question.items()),
                f"answer {pos+1} must carry the panel ID, pair and cutoff emitted by the planner")
        good = [d for d in range(lower[i], upper[i]+1, 2) if (bucket(i,d) <= k) == answer["yes"]]
        require(bool(good), f"answer {pos+1} conflicts with the current bounds")
        tighten(i, min(good), max(good))
    raise RuntimeError("unreachable")


def unique_names(pairs):
    result = {}
    for key,value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", help="JSON file, or - for stdin")
    args = parser.parse_args()
    try:
        raw = sys.stdin.read() if args.panel == "-" else Path(args.panel).read_text(encoding="utf-8")
        answer = plan(json.loads(raw, object_pairs_hook=unique_names))
    except (OSError, ValueError) as error:
        parser.exit(2, f"No verdict: {error}\n")
    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
