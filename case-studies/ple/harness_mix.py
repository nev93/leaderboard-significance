"""Exact arithmetic robustness of a published score gap to plain reweighting."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import csv, hashlib, json

H = ("agy", "claude-code", "codex", "hermes", "opencode", "openhands", "pi")
GRID = "1d6e808b620d8ae90cfabaa1e30b842a97e15e99fbb3282ec696668b5924de82"
ROUND = F(1,1000)
KEEP = F(1,100) + ROUND
MOVE = F(1,10)

def lower_at_radius(x, rho):
    weakest = min(x)
    avg = sum(x,F(0))/len(x)
    for donor in sorted(x, reverse=True):
        if donor == weakest or rho == 0: break
        take = min(rho,F(1,len(x)))
        avg -= take*(donor-weakest)
        rho -= take
    return avg

def radius_to_tie(x):
    if sum(x)<0:x=[-e for e in x]
    remaining = sum(x,F(0))/len(x)
    if not remaining:return F(0)
    bottom=min(x)
    if bottom>0:return None
    work=F(0)
    for donor in sorted(x,reverse=True):
        if donor==bottom:break
        take=min(F(1,len(x)),remaining/(donor-bottom))
        work+=take
        remaining-=take*(donor-bottom)
        if remaining==0:return work
    raise AssertionError("Tie must be reachable if an endpoint is not positive.")

def checks():
    Q=[(F(i,12),F(j,12),F(12-i-j,12)) for i in range(13) for j in range(13-i)]
    U=(F(1,3),)*3
    C={}
    for x in Q:
        d=sum(abs(a-b) for a,b in zip(x,U))/2
        C.setdefault(d,[]).append(x)
    for d in C:
        C[d]=[x for x in Q if sum(abs(a-b) for a,b in zip(x,U))/2<=d]
    n=0
    for g in product(range(-2,3),repeat=3):
        for r,ws in C.items():
            brute=min(sum(w*x for w,x in zip(v,g)) for v in ws)
            assert lower_at_radius(g,r)==brute
            n+=1
    return n

def main():
    here=Path(__file__).resolve().parent
    file=here / "data/ple_bench_grids.csv"
    raw=file.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==GRID
    sets={}
    for row in csv.DictReader(raw.decode().splitlines()):
        s=row["set"];h=row["harness"];m=row["model"]
        if s not in ("dev","test") or row["domain"]!="overall" or h not in H:continue
        assert row["n_tasks"]==("29" if s=="dev" else "56")
        cell=sets.setdefault(s,{})
        assert (m,h) not in cell
        cell[m,h]=F(row["score"])
    M=sorted({m for m,h in sets["dev"] if all((m,j) in sets[s] for s in sets for j in H)})
    assert len(M)==21
    stats={s:dict(reversal=0,robust_all_mixtures=0,robust_at_10pct=0,not_robust_at_10pct=0,equal_weight_rounding_uncertain=0) for s in sets}
    replicate=[];agreement=0
    for a,b in combinations(M,2):
        V={s:[d[a,h]-d[b,h] for h in H] for s,d in sets.items()}
        agreement+=sum(V["dev"])*sum(V["test"])>0
        W=[];w=[]
        for s,d in V.items():
            z=stats[s]
            z["reversal"]+=max(d)>=KEEP and min(d)<=-KEEP
            z["robust_all_mixtures"]+=min(d)>ROUND or max(d)<-ROUND
            oriented=d if sum(d)>0 else [-v for v in d]
            rad=radius_to_tie(oriented)
            if rad is not None:
                assert lower_at_radius(oriented,rad)==0
            if sum(oriented)/len(H)<=ROUND:
                z["equal_weight_rounding_uncertain"]+=1
            else:
                k="robust_at_10pct" if lower_at_radius(oriented,MOVE)>ROUND else "not_robust_at_10pct"
                z[k]+=1
            W.append(rad)
        for i,j in combinations(range(len(H)),2):
            d,t=V["dev"],V["test"]
            vals=[d[i],t[i],-d[j],-t[j]]
            mag=max(min(vals),min(-k for k in vals))
            if mag>=KEEP:
                w.append((mag,H[i],H[j],float(d[i]),float(d[j]),float(t[i]),float(t[j])))
        if w:
            ex=max(w)
            replicate.append({"models":[a,b],"witness_harness_pairs":len(w),"minimum_gap_minus_rounding":float(ex[0]-ROUND),"harnesses":[ex[1],ex[2]],"dev_gaps":list(ex[3:5]),"test_gaps":list(ex[5:7]),"equal_weight_direction_agrees":sum(V["dev"])*sum(V["test"])>0})
    out={
        "data_sha256":GRID,"complete_models":len(M),"model_pairs":len(list(combinations(M,2))),
        "grid_oracle_tests":checks(),"equal_weight_same_direction_both_splits":agreement,
        "split_summaries":stats,
        "same_harness_reversal_both_splits":len(replicate),
        "same_harness_reversal_with_equal_weight_agreement":sum(x["equal_weight_direction_agrees"] for x in replicate),
        "top_reproduced_witnesses":sorted(replicate,key=lambda x:(-x["minimum_gap_minus_rounding"],x["models"]))[:5],
    }
    assert out==json.loads((here / "expected-harness-mix.json").read_text())
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
