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

def independently_verify(lo,hi,trace,truth,reported):
    n=len(lo)
    L=list(lo); H=list(hi)
    for i,k,ans in trace:
        assert bool(truth[i]<=k)==ans
        if ans:H[i]=min(H[i],k)
        else:L[i]=max(L[i],k+1)
    # Reference implementation by rank-counting; distinct from sorted stepping.
    def count_based(x):
        r=next((k-1 for k in range(1,n+1) if sum(b<=k for b in x)<k),n)
        return {i for i,b in enumerate(x) if b<=r}
    assert all(count_based(x)==reported for x in (L,H,truth))

def minimum_record_support(lo,hi,t):
    R=signs(t)
    r=len(R)
    support={i for i in range(len(t)) if i not in R and lo[i]<=r+1}
    for k in range(1,r+1):
        n=sum((t[i] if i in support else hi[i])<=k for i in R)
        candidates=sorted((i for i in R-support if t[i]<=k<hi[i]),key=lambda i:(-hi[i],i))
        support.update(candidates[:max(0,k-n)])
    return support

def compress_certificate(lo,hi,t,support):
    S=signs(t)
    r=len(S)
    transcript=[(i,t[i],True) if i in S else (i,r+1,False) for i in sorted(support)]
    independently_verify(lo,hi,transcript,t,S)
    return transcript

def main():
    import sys
    rng=random.Random(54091)
    for _ in range(450):
        n=rng.randint(1,5)
        triples=[sorted(rng.choices(range(1,n+2),k=3)) for _ in range(n)]
        lo,t,hi=map(list,zip(*triples))
        for style in ('mid','robust','next','last','next-high'):
            S,T,(L,H)=policy(lo,hi,lambda i,k:t[i]<=k,style)
            independently_verify(lo,hi,T,t,S)
            assert all(signs(z)==S for z in product(*(range(l,h+1) for l,h in zip(L,H))))
    print('synthetic: 1350 certificate checks plus exhaustive retained worlds')
    data=json.loads(Path(sys.argv[1]).read_text())
    out=[]
    for fam,rows in data['rows'].items():
        n=len(rows)
        thresholds=[A/(n-k) for k in range(n)]
        b=lambda x:bisect_left(thresholds,x)+1
        truth=[b(p(sum(r['discordants']),abs(r['discordants'][0]-r['discordants'][1]))) for r in rows]
        for mode in ('integer','rounded'):
            lo,hi=map(list,zip(*(map(b,endpoint(row,mode)) for row in rows)))
            assert all(l<=t<=h for l,t,h in zip(lo,truth,hi))
            for style in ('mid','robust','next','last','next-high'):
                S,T,_=policy(lo,hi,lambda i,k:truth[i]<=k,style)
                independently_verify(lo,hi,T,truth,S)
                out.append(dict(family=fam,style=style,channel=mode,questions=len(T),pairs=len({i for i,k,y in T}),rejections=len(S),trace=T))
    for mode in ('integer','rounded'):
     for style in ('mid','robust','next','last','next-high'):
        for filt in ('fixed_hash_pairs','top_sample_neighbors'):
            x=[r for r in out if r['channel']==mode and r['style']==style and filt in r['family']]
            print(mode, style, filt, sum(r['questions'] for r in x),sum(r['pairs'] for r in x),[r['questions'] for r in x])

    tot={}
    for fam,rows in data['rows'].items():
        n=len(rows); thresholds=[A/(n-k) for k in range(n)]
        b=lambda x:bisect_left(thresholds,x)+1
        truth=[b(p(sum(r['discordants']),abs(r['discordants'][0]-r['discordants'][1]))) for r in rows]
        for mode in ('integer','rounded'):
            lo,hi=map(list,zip(*(map(b,endpoint(row,mode)) for row in rows)))
            support=minimum_record_support(lo,hi,truth)
            cert=compress_certificate(lo,hi,truth,support)
            tot[mode]=tot.get(mode,0)+len(cert)
    assert tot=={'integer':32,'rounded':44}
    for channel,want,near in (('integer',43,4),('rounded',59,15)):
        entries=[r for r in out if r['channel']==channel and r['style']=='next']
        assert sum(r['questions'] for r in entries)==want
        assert sum(r['questions'] for r in entries if 'top_sample_neighbors' in r['family'])==near
    print('retrospective minimum certificate bits',tot)

    for _ in range(450):
        n=rng.randint(1,5)
        z=[sorted(rng.choices(range(1,n+2),k=3)) for _ in range(n)]
        lo,t,hi=map(list,zip(*z))
        S=signs(t)
        def valid(mask):
            return all(signs([t[j] if mask>>j&1 else bound[j] for j in range(n)])==S for bound in (lo,hi))
        k=min(mask.bit_count() for mask in range(1<<n) if valid(mask))
        support=minimum_record_support(lo,hi,t)
        assert len(support)==k
        compress_certificate(lo,hi,t,support)
    print('450 small exact minima independently enumerated')

if __name__=="__main__":
    main()
