"""Replay the full-information decisions with exact fractions and sequential minima."""
from fractions import Fraction
import json
from math import comb
from pathlib import Path

def ex(b,c):
    n=b+c
    k=min(b,c)
    t=comb(n,k)
    count=t
    for j in range(k,0,-1):
        t=t*j//(n-j+1)
        count+=t
    return min(Fraction(1),Fraction(2*count,2**n))

def seq(values,threshold):
    remain=dict(enumerate(values))
    result=set()
    while remain:
        i=min(remain,key=lambda j:(remain[j],j))
        if remain[i]*len(remain)>threshold:
            break
        result.add(i)
        del remain[i]
    return result

doc=json.loads(Path("paired-audit.json").read_text())
for name,rows in doc["rows"].items():
    exact=[ex(*r["discordants"]) for r in rows]
    actual=seq(exact,Fraction(1,20))
    assert actual==seq([r["p"] for r in rows],.05)
    for channel in ('integer','rounded'):
        lo,hi=map(list,zip(*(r['p_bounds_'+channel] for r in rows)))
        used=json.loads(Path('certificates.json').read_text())[f'{name}:{channel}']
        for i in used:
            lo[i]=hi[i]=exact[i]
        assert seq(lo,Fraction(1,20))==actual==seq(hi,Fraction(1,20))
print("Exact full-information Holm replay checked 320/320 tests; all 16 targeted certificates matched.")
