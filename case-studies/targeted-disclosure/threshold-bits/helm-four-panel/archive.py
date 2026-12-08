"""Recompute the five-subject result from hash-locked HELM archive objects."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path
from urllib.request import urlopen

from receiver import intervals
from selector import policy
from verify import HERE, digest, pack, require


def get(cache, row, file):
    gen, expected = row["objects"][file]
    target = cache / (row["model"] + "__" + file)
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(row["base"] + "/" + file + "?generation=" + gen, timeout=45) as r:
            require(r.headers.get("x-goog-generation") == gen, "wrong object generation")
            data = r.read(20_000_001)
        require(len(data) <= 20_000_000 and sha256(data).hexdigest() == expected,
                "download digest mismatch: " + row["model"] + "/" + file)
        target.write_bytes(data)
    require(sha256(data).hexdigest() == expected, "cache digest mismatch: " + str(target))
    return json.loads(data)


def read_model(cache, row):
    spec, state, stats = [get(cache, row, f) for f in
                          ("run_spec.json", "scenario_state.json", "per_instance_stats.json")]
    require(spec["name"] == row["run"] and spec["adapter_spec"] == state["adapter_spec"],
            "source or adapter mismatch")
    items, validation, scores = {}, set(), {}
    for request in state["request_states"]:
        x = request["instance"]
        i = x["id"]
        require(i not in items and i not in validation and x["split"] in ("test", "valid"),
                "unexpected ID or split")
        if x["split"] == "valid":
            validation.add(i)
            continue
        require(request["train_trial_index"] == 0 and not request["prompt_truncated"],
                "trial or truncation mismatch")
        key = json.dumps([x["input"], x["references"]], ensure_ascii=False,
                         sort_keys=True, separators=(",", ":")).encode()
        items[i] = (sha256(key).hexdigest(), request["output_mapping"])
    for score in stats:
        i = score["instance_id"]
        hits = [s for s in score["stats"] if s["name"] == {"name":"exact_match", "split":"test"}]
        if i in validation:
            require(not hits, "test score on validation item")
            continue
        require(i in items and i not in scores and score["train_trial_index"] == 0 and len(hits) == 1,
                "missing or duplicate test score")
        s = hits[0]
        require(s["count"] == 1 and s["sum"] in (0,1) and
                all(s[k] == s["sum"] for k in ("min", "max", "mean")), "nonbinary score")
        scores[i] = int(s["sum"])
    require(set(scores) == set(items), "incomplete scores")
    return items, scores


def holm(p):
    result = set()
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        if p[i] * 20 * (len(p) - rank) > 1:
            break
        result.add(i)
    return result


def measure(ids, rows):
    totals = [sum(v[k] for k in ids) for v in rows]
    pvalues = []
    for a,b in combinations(rows, 2):
        x = sum(a[k] > b[k] for k in ids)
        y = sum(b[k] > a[k] for k in ids)
        tail = sum(comb(x+y,j) for j in range(min(x,y)+1))
        pvalues.append(min(F(1), F(2*tail, 2**(x+y))))
    lo, hi, cuts = intervals(len(ids), totals)
    truth = holm(pvalues)
    ask = lambda i,k: pvalues[i] <= cuts[k-1]
    runs = {}
    for style in ("next", "next-high"):
        chosen, trace, _ = policy(lo, hi, ask, style)
        require(chosen == truth, "adaptive mask disagrees with full analysis")
        runs[style] = trace
    # Pair order fixed; cutoff within a pair is the midpoint of its remaining interval.
    L,H = lo.copy(),hi.copy()
    sign = lambda x: holm([cuts[v-1] if v <= len(cuts) else F(1) for v in x])
    calls = 0
    for i in range(len(pvalues)):
        while L[i] < H[i] and sign(L) != sign(H):
            k = (L[i] + H[i])//2
            if ask(i,k): H[i] = k
            else: L[i] = k+1
            calls += 1
        if sign(L) == sign(H):
            break
    require(sign(L) == sign(H) == truth, "fixed mask disagrees with full analysis")
    run = runs["next"]
    output = {"adaptive":len(run), "wider_upper":len(runs["next-high"]), "fixed":calls,
              "rejected_pairs":sorted(truth), "address_digest":digest([[i,k] for i,k,_ in run])}
    bits = "".join("1" if a else "0" for _,_,a in run)
    frame = {"ordered_totals":totals, "item_count":len(ids), "bit_count":len(bits), "packed_hex":pack(bits)}
    return pvalues, output, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    cache = parser.parse_args().cache
    source = json.loads((HERE / "sources.json").read_text())
    outputs = json.loads((HERE / "reference.json").read_text())
    frames = json.loads((HERE / "frames.json").read_text())
    excluded = "us_foreign_policy"
    require(set(source) == set(outputs) | {excluded} and len(outputs) == 4, "incomplete roster")
    for name, spec in source.items():
        c = cache / name
        c.mkdir(exist_ok=True, parents=True)
        roster = spec["roster"]
        require(len(roster) == len(set(r["model"] for r in roster)) == 12, "bad model roster")
        with ThreadPoolExecutor(max_workers=6) as pool:
            raw = list(pool.map(lambda r: read_model(c,r), roster))
        items = raw[0][0]
        require(len(items) == spec["items"] and all(t == items for t,_ in raw),
                name + ": inconsistent items or answer maps across models")
        ordered = sorted(items)
        rows = [scores for _,scores in raw]
        duplicates = {k:n for k,n in Counter(x[0] for x in items.values()).items() if n > 1}
        if name == excluded:
            # Gate is enforced before scoring. Only this exact failure runs the separate diagnostic.
            key = "7f3d32859c2df495a51ae5649329876ea85fadc787a2ad82ae7dc5ddb1a3724f"
            require(len(ordered) == 100 and duplicates == {key:2}, "wrong refusal reason")
            copies = sorted(i for i in items if items[i][0] == key)
            require(copies == ["id48", "id59"] and items[copies[0]] == items[copies[1]] and
                    all(all(v[i] == 1 for i in copies) for v in rows), "duplicate diagnostic changed")
            both, o, _ = measure(ordered, rows)
            require(len(o["rejected_pairs"]) == 2 and (o["adaptive"], o["fixed"]) == (21,106),
                    "full duplicated panel diagnostic changed")
            for remove in copies:
                single, v, _ = measure([i for i in ordered if i != remove], rows)
                require(single == both and v["rejected_pairs"] == o["rejected_pairs"] and
                        (v["adaptive"], v["fixed"]) == (21,106), "de-duplication sensitivity changed")
            print(f"{name}: excluded (100 test IDs, 99 unique keys); diagnostic 21/106 unchanged")
            continue
        require(not duplicates, name + ": duplicate canonical item")
        _, out, frame = measure(ordered, rows)
        require(out == outputs[name] and frame == frames[name], name + ": replay mismatch")
        print(f"{name}: {out['adaptive']} / {out['wider_upper']} / {out['fixed']}", flush=True)
    print("Verified four scored subjects and the fifth subject's specific refusal and sensitivity check.")

if __name__ == "__main__":
    main()
