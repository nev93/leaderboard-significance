"""Frozen endpoint and policy functions from the original threshold-bits/check.py."""
from fractions import Fraction
from functools import lru_cache
from bisect import bisect_left
from itertools import product
import json, random
from pathlib import Path

A=Fraction(1,20)
@lru_cache(None)
def p(m,d):
    if d<=1:return Fraction(1)
    from math import comb
    k=(m-d)//2
    t=comb(m,k)
    s=t
    for j in range(k,0,-1):
        t=t*j//(m-j+1)
        s+=t
    return min(Fraction(1),Fraction(2*s,2**m))

def endpoint(row,mode):
    n=row['n']
    def pool(j):
        if mode=='integer':return [row['totals'][j]]
        return [a for a in range(n+1) if (2000*a+n)//(2*n)==row['rounded'][j]]
    vals=[(p(abs(a-b),abs(a-b)),p(min(a+b,2*n-a-b),abs(a-b))) for a,b in product(pool(0),pool(1))]
    return min(x for x,y in vals),max(y for x,y in vals)

def signs(b):
    ranks=sorted(range(len(b)),key=lambda i:(b[i],i))
    for k,i in enumerate(ranks,1):
        if b[i]>k:return set(ranks[:k-1])
    return set(ranks)

def policy(lo,hi,ask,style):
    lo=list(lo); hi=list(hi); m=len(lo); trace=[]
    for _ in range(m*m+1):
        certain=signs(hi); possible=signs(lo)
        if certain==possible:return possible,trace,(lo,hi)
        pool=possible-certain
        opts=[(i,k) for i in pool for k in range(lo[i],hi[i])]
        assert opts
        if style in ('next','last','next-high'):
            k=len(certain)+1 if style!='last' else len(possible)
            eligible=[j for j in pool if lo[j]<=k<hi[j]]
            if eligible:
                i=min(eligible,key=lambda j:(lo[j],hi[j] if style!='next-high' else -hi[j],j))
            else:
                i,k=min(opts)
        elif style=='mid':
            i=min(pool,key=lambda j:(lo[j],j))
            k=(lo[i]+hi[i])//2
        else:
            def metric(t):
                i,k=t
                yes=hi.copy(); no=lo.copy()
                yes[i]=k; no[i]=k+1
                a=len(possible-signs(yes)); b=len(signs(no)-certain)
                if style=='robust':
                    return min(a,b),max(a,b),-abs(lo[i]+hi[i]-2*k-1),-i,-k
                return max(a,b),min(a,b),-abs(lo[i]+hi[i]-2*k-1),-i,-k
            i,k=max(opts,key=metric)
        ans=ask(i,k)
        trace.append((i,k,ans))
        if ans:hi[i]=k
        else:lo[i]=k+1
    raise AssertionError('work bound exhausted')
