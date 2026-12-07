#!/usr/bin/env python3
"""Reproduce split-overlap audit and replay illustrative rollout-gate controls."""
import argparse, csv, hashlib, io, json
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
from collections import Counter

PIN = "aca40140670aeb810b5b0963b0a6c573e9bd5206c66e2fbab6ff2571f0f3d1b7"
METADATA_URL = "https://huggingface.co/datasets/google/fleurs/resolve/ab9a4b3b06dd4c34e86e048ad3ad84f7b149af5e/data/metadata.zip"
LOCALES = ("en_us", "pl_pl", "sv_se")
DIRECTIONS = ("pl>en", "en>pl", "sv>en", "en>sv")
ALPHA, TARGET = F(1,20), F(1,50)
REPORT = frozenset("en>ar en>cs en>hi en>ja en>ko en>pt zh>en fr>en de>en id>en ru>en es>en".split())
LIMITS = dict(start_ms=150, lag_ms=200)  # illustrative regression margins, not vendor targets
CEILINGS = dict(start_ms=3000, lag_ms=5000)  # illustrative absolute ceilings
REPORT_LATENCY_SECONDS = {"initial":[3.20,1.83],"ongoing":[4.00,4.81]}

def digest(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1 << 20),b""):
            h.update(block)
    return h.hexdigest()

def fetch_metadata(path):
    received = 0
    with urlopen(METADATA_URL,timeout=20) as source, path.open("wb") as target:
        while True:
            chunk = source.read(1 << 20)
            if not chunk:
                break
            received += len(chunk)
            if received > 70_000_000:
                raise ValueError("Metadata archive exceeded the 70 MB download cap")
            target.write(chunk)

def preflight(path):
    if digest(path) != PIN:
        raise ValueError("FLEURS metadata archive checksum mismatch")
    ids, stats = {}, {}
    with ZipFile(path) as z:
        for loc in LOCALES:
            names, count = set(), Counter()
            with z.open(f"metadata/{loc}/test.tsv") as raw:
                for row in csv.reader(io.TextIOWrapper(raw, encoding="utf8"),delimiter="\t",quoting=csv.QUOTE_NONE):
                    if len(row)!=7 or not row[0].isdigit() or row[1] in names:
                        raise ValueError(f"Unexpected metadata or duplicate file in {loc}")
                    names.add(row[1])
                    count[int(row[0])] += 1
            ids[loc] = set(count)
            stats[loc] = [len(names),len(count),sum(c>1 for c in count.values())]
    joined = {
        "en_pl":len(ids["en_us"] & ids["pl_pl"]),
        "en_sv":len(ids["en_us"] & ids["sv_se"]),
        "all_three":len(set.intersection(*ids.values())),
    }
    expected=dict(en_us=[647,350,297],pl_pl=[758,330,273],sv_se=[759,341,285])
    assert stats == expected, stats
    assert joined == dict(en_pl=330,en_sv=341,all_three=322), joined
    return {"recordings_distinct_ids_ids_recorded_multiple_times":stats,"matched_underlying_sentence_ids":joined}

def usable(r):
    return isinstance(r.get("setup"),str) and bool(r["setup"]) and r.get("ref")=="human-verified" and all(
        type(r.get(key)) is int and r[key]>=0 for key in ("start_ms","lag_ms")
    )

def judge(rows, manifest, *, representative_independent):
    """Only an illustrative global evidence decision, with external design assumptions."""
    if not representative_independent:
        return "NOT_EVALUABLE", "No representative, independent session design"
    if set(manifest)!=set(DIRECTIONS):
        return "NOT_EVALUABLE", "Missing direction in preregistered manifest"
    expected = set()
    for d, session_ids in manifest.items():
        if not session_ids or len(session_ids)!=len(set(session_ids)):
            return "NOT_EVALUABLE", "Missing or duplicated planned session"
        expected |= {(d,s) for s in session_ids}
    tab = {}
    for r in rows:
        k=(r.get("direction"),r.get("session"))
        if k not in expected or k in tab:
            return "NOT_EVALUABLE", "Missing, mismatched or duplicated session ID"
        tab[k]=r
    if set(tab)!=expected:
        return "NOT_EVALUABLE", "Missing attempted session"
    bad = Counter()
    for (d,s),r in tab.items():
        if r.get("completion")=="timeout":
            bad[d]+=1
            continue
        # Both baselines and candidate share the exact preregistered input/harness key.
        if r.get("completion")!="completed" or not all(usable(r.get(x,{})) for x in ("baseline","candidate")):
            return "NOT_EVALUABLE", "Missing telemetry or verified reference"
        old,new=r["baseline"],r["candidate"]
        if old["setup"]!=new["setup"] or type(new.get("critical_error")) is not bool:
            return "NOT_EVALUABLE", "Mismatched input conditions or missing adjudication"
        if new["critical_error"] or any(new[k]-old[k]>v or new[k]>CEILINGS[k] for k,v in LIMITS.items()):
            bad[d]+=1
    if bad:
        return "HOLD", dict(bad)
    if any((1-TARGET)**len(ids)>ALPHA for ids in manifest.values()):
        return "HOLD", "Too few independent sessions despite zero bad outcomes"
    return "ILLUSTRATIVE_GATE_CLEAR", "All directions clear; not a production authorization"

def tests():
    def fixture(n):
        m={d:[f"{d}:{i}" for i in range(n)] for d in DIRECTIONS}
        def arm(start,lag,key):
            return dict(start_ms=start,lag_ms=lag,setup=key,ref="human-verified",critical_error=False)
        r=[dict(direction=d,session=s,completion="completed",baseline=arm(2000,1000,s),
                candidate=arm(1000,1000,s)) for d in m for s in m[d]]
        return r,m
    from copy import deepcopy
    rows,m=fixture(149)
    tests=[("149 clean per direction", rows,m,True,"ILLUSTRATIVE_GATE_CLEAR")]
    low,ml=fixture(148); tests.append(("148 clean per direction",low,ml,True,"HOLD"))
    tests += [("known row missing",rows[:-1],m,True,"NOT_EVALUABLE"),
              ("duplicate session",rows[:-1]+[rows[0]],m,True,"NOT_EVALUABLE"),
              ("unrepresentative source design",rows,m,False,"NOT_EVALUABLE")]
    for key,value,want in [
        ("completion","timeout","HOLD"),("lag_ms",1400,"HOLD"),
        ("critical_error",True,"HOLD"),("setup","other audio","NOT_EVALUABLE"),
        ("ref","pseudo","NOT_EVALUABLE"),("start_ms",None,"NOT_EVALUABLE"),
    ]:
        r=deepcopy(rows)
        (r[0] if key=="completion" else r[0]["candidate"])[key]=value
        tests.append((key,r,m,True,want))
    out={}
    for name,rs,ms,attest,want in tests:
        actual,_=judge(rs,ms,representative_independent=attest)
        assert actual==want,(name,actual,want)
        out[name]=actual
    # Separate diagnostic: equal marginal severe-error counts do not identify new-only harm.
    old={0,1}
    worlds=[{0,1},{2,3}]
    assert [len(x-old) for x in worlds]==[0,2] and all(len(x)==len(old) for x in worlds)
    assert 0.98**149<=.05<0.98**148 and 0.98**217<=.05/4<0.98**216
    assert len(REPORT)==12 and not REPORT.intersection(DIRECTIONS)
    a,b=REPORT_LATENCY_SECONDS.values()
    assert a[1]<a[0] and b[1]>b[0]
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group()
    source.add_argument("--metadata",type=Path)
    source.add_argument("--fetch-metadata",action="store_true",help="Download only the pinned public metadata archive (65 MB)")
    opt=p.parse_args()
    report={"public_report_directions":sorted(REPORT),"requested_directions_not_listed":list(DIRECTIONS),
            "public_pooled_latency_3_5_then_4_seconds":REPORT_LATENCY_SECONDS,
            "synthetic_controls":tests(),
            "single_global_claim_sessions_per_direction":149,
            "four_simultaneous_separate_claims_bonferroni_per_direction":217}
    if opt.fetch_metadata:
        with TemporaryDirectory() as folder:
            path=Path(folder)/"metadata.zip"
            fetch_metadata(path)
            report["fleurs_metadata_preflight"]=preflight(path)
    elif opt.metadata:
        report["fleurs_metadata_preflight"]=preflight(opt.metadata)
    print(json.dumps(report,indent=2))
