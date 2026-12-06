"""Fixed-family Holm disclosure audit: inference over supplied p-value intervals."""
import json
from itertools import combinations
from math import comb
from fractions import Fraction
from pathlib import Path
from random import Random

def holm(p, alpha=.05):
    ordering = sorted(range(len(p)),key=lambda i:(p[i],i))
    out=set()
    for k,i in enumerate(ordering):
        if p[i] > alpha/(len(p)-k):
            break
        out.add(i)
    return out

def explore(lo,hi,p,order):
    lo,hi=lo[:],hi[:]
    spent=[]
    while holm(lo)!=holm(hi):
        left=[i for i in range(len(p)) if lo[i]!=hi[i] and i not in spent]
        if order=='pivot':
            # Guaranteed-in paths can be removed and guaranteed-out paths cannot
            # be ahead of a rejection. Prefer uncertain, still-unrevealed pairs.
            unresolved=holm(lo)-holm(hi)
            left=[i for i in left if i in unresolved] or left
        assert left
        i=min(left,key=(lambda i:(lo[i],i)) if order in ('lower','pivot') else (lambda i:i))
        lo[i]=hi[i]=p[i]
        spent.append(i)
    assert holm(lo)==holm(p)
    return spent

def optimum(lo,hi,p,alpha=.05):
    """Offline minimum certificate relative to the rectangular interval envelope."""
    M=len(p)
    rset=holm(p,alpha)
    r=len(rset)
    must={i for i in range(M) if i not in rset and lo[i]<=alpha/(M-r)}
    chosen=set()
    for k in range(1,r+1):
        t=alpha/(M-k+1)
        n=sum((p[i] if i in chosen else hi[i])<=t for i in rset)
        candidates=[i for i in rset-chosen if p[i]<=t<hi[i]]
        chosen.update(sorted(candidates,key=lambda i:(-hi[i],i))[:max(0,k-n)])
    used=must|chosen
    assert holm([p[i] if i in used else lo[i] for i in range(M)],alpha)==rset
    assert holm([p[i] if i in used else hi[i] for i in range(M)],alpha)==rset
    return used

def test():
    rng=Random(2419)
    grid=[.001,.004,.01,.015,.02,.025,.04,.05,.2,1.]
    for _ in range(500):
        n=rng.choice(range(1,8))
        z=[sorted(rng.choices(grid,k=3)) for _ in range(n)]
        lo,p,hi=map(list,zip(*z))
        target=holm(p)
        minimum=len(optimum(lo,hi,p))
        # Exhaustive alternative for the offline minimum, including ties at cutoffs.
        feas=lambda S: all(holm([p[i] if i in S else e[i] for i in range(n)])==target for e in (lo,hi))
        assert not any(feas(S) for k in range(minimum) for S in combinations(range(n),k))

def main():
    test()
    source=json.loads(Path('paired-audit.json').read_text())
    out=[]; certificates={}
    for name, rows in source['rows'].items():
        p=[r['p'] for r in rows]
        for mode in ('integer','rounded'):
            lo,hi=map(list,zip(*(r['p_bounds_'+mode] for r in rows)))
            assert all(a-1e-13<=b<=c+1e-13 for a,b,c in zip(lo,p,hi))
            certificates[f"{name}:{mode}"]=explore(lo,hi,p,"pivot")
            out.append(dict(family=name,channel=mode,final_rejections=len(holm(p)),
                            initial_unresolved=len(holm(lo)-holm(hi)),full=len(rows),
                            fixed_order=len(explore(lo,hi,p,'fixed')),
                            lower_first=len(explore(lo,hi,p,'lower')),
                            pivot=len(explore(lo,hi,p,'pivot')),
                            offline_minimum=len(optimum(lo,hi,p))))
    Path("certificates.json").write_text(json.dumps(certificates,indent=2)+"\n")
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    main()
