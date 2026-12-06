"""Independent exact-integer check of the headline HellaSwag screening decisions."""
import json
from functools import lru_cache
from math import comb

@lru_cache(maxsize=None)
def below(m,d):
    if d <= 1:
        return False
    assert 0 <= d <= m and (m-d)%2 == 0
    k = (m-d)//2
    threshold = 1 << m
    term = comb(m,k)
    total = term
    # Compare 2*tail < 1/20 using integers, walking the tail from its largest term.
    for j in range(k,0,-1):
        if 40*total >= threshold:
            return False
        term = term*j//(m-j+1)
        total += term
    return 40*total < threshold

def join(flags):
    return 'below' if flags == {True} else 'not_below' if flags == {False} else 'ambiguous'

def pair(a,b,n):
    d=abs(a-b)
    lo=max(0,a+b-n)
    hi=min(a,b)
    return {below(a+b-2*h,d) for h in (lo,hi)}

def consistent(total,reported,n):
    return 2*n*reported-n <= 2000*total < 2*n*reported+n

doc=json.load(open('output.json'))
key='hellaswag:top_sample_neighbors'
rows=doc['rows'][key]
assert len(set(i for row in rows for i in row['models']))==80
for row in rows:
    n=row['n']
    a,b=row['totals']
    ra,rb=row['rounded']
    A=[x for x in range(n+1) if consistent(x,ra,n)]
    B=[x for x in range(n+1) if consistent(x,rb,n)]
    assert join(set().union(*(pair(x,y,n) for x in A for y in B)))==row['verdict_rounded']
    assert join(pair(a,b,n))==row['verdict_integer']
    m1,m2=row['discordants']
    assert join({below(m1+m2,abs(m1-m2))})==row['verdict_paired']
print(f'Exact integer replay passed {len(rows)}/{len(rows)} headline comparisons.')
