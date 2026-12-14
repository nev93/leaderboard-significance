"""Cross-check every resulting verdict against full-disclosure exact Holm."""
from collections import defaultdict, Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import comb
from plan import plan, exact_p


def scope(names, cohort="fixture/dev"):
    return {"dataset_split": cohort, "item_manifest_sha256": "1"*64,
            "scorer_version": "fixture/1", "runs": {n: "fixture/"+n for n in names}}


def truth(counts):
    ps = {}
    for pair, (a,b) in counts.items():
        tail = 2*sum(comb(a+b,j) for j in range(min(a,b)+1))
        ps[pair] = min(Fraction(1), Fraction(tail,1<<(a+b)))
    family = sorted(ps, key=lambda x:(ps[x],x))
    selected = set()
    for rank,pair in enumerate(family):
        if ps[pair] > Fraction(1,20*(len(family)-rank)):
            break
        selected.add(pair)
    return ps,selected


def exhaustive():
    names = ("A","B","C")
    pairs = list(combinations(range(3),2))
    labels = list(combinations(names,2))
    row_types = list(product((0,1), repeat=3))
    stats = Counter()
    for n in (7,9):
        groups = defaultdict(list)
        for rows in combinations_with_replacement(row_types,n):
            totals = tuple(map(sum,zip(*rows)))
            counts = {label:(sum(r[i]>r[j] for r in rows),sum(r[j]>r[i] for r in rows))
                      for label,(i,j) in zip(labels,pairs)}
            groups[totals].append(truth(counts))
            stats["binary_panels"] += 1
        for totals, worlds in groups.items():
            first = dict(item_count=n, matched_panel=True, totals=dict(zip(names,totals)), answers=[], provenance=scope(names))
            def walk(doc, left):
                out=plan(doc)
                stats["reachable_states"]+=1
                rejected=set(map(tuple,out["reject"]))
                retained=set(map(tuple,out["retain"]))
                assert all(rejected<=answer and not (retained&answer) for _,answer in left)
                if out["complete"]:
                    assert all(answer==rejected for _,answer in left)
                    return
                q=out["next_question"]
                parts=defaultdict(list)
                for ps,ans in left:
                    parts[ps[tuple(q["pair"])]<=Fraction(q["p_at_most"])].append((ps,ans))
                stats["globally_forced_queries"]+=len(parts)==1
                for bit,branch in parts.items():
                    walk(dict(doc,answers=doc["answers"]+[dict(q,yes=bit)]),branch)
            walk(first,worlds)
    return stats


def same_totals():
    totals=dict(item_count=100,matched_panel=True,totals={"A":60,"B":50},provenance=scope(("A","B")))
    initial=plan(totals)
    q=initial["next_question"]
    assert q==dict(pair=["A","B"],p_at_most="1/20",panel_id=initial["panel_id"])
    assert "fixture/dev" in initial["ask_the_data_owner"] and "fixture/A" in initial["ask_the_data_owner"]
    preview=plan(dict(totals,provenance=None))
    assert preview["provenance_needed_for_reply"] and preview["ask_the_data_owner"] is None
    assert exact_p(14,10)<Fraction(1,20)<exact_p(40,10)
    outcomes=[plan(dict(totals,answers=[dict(q,yes=state)])) for state in (True,False)]
    assert outcomes[0]["reject"]==[["A","B"]] and outcomes[1]["retain"]==[["A","B"]]
    for malformed in (dict(totals,matched_panel=False),dict(totals,totals={"A":60.0,"B":50}),
                      dict(totals,answers=[dict(q,yes="false")]),
                      dict(totals,answers=[dict(q,yes=False,p_at_most="1/21")]),
                      dict(totals,answers=[dict(q,yes=False),dict(q,yes=True)]),
                      dict(totals,provenance=None,answers=[dict(q,yes=True)]),
                      dict(totals,provenance=scope(("A","B"),"other/test"),answers=[dict(q,yes=True)]),
                      dict(totals,provenance={**totals["provenance"],"scorer_version":"other"},answers=[dict(q,yes=True)]),
                      dict(totals,provenance={**totals["provenance"],"runs":{"A":"newA","B":"newB"}},answers=[dict(q,yes=True)])):
        try:
            plan(malformed)
        except ValueError:
            continue
        raise AssertionError("invalid input produced a verdict")


if __name__=="__main__":
    same_totals()
    print("Two matched binary panels with identical totals can produce opposite decisions.")
    print(dict(exhaustive()))
