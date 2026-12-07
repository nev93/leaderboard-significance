import concurrent.futures, hashlib, itertools, math, random, selectors, statistics, subprocess, sys, tempfile, urllib.parse, urllib.request
import json
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

D=Path(__file__).resolve().parent
LOCK=D/'protocol-lock.json'
def sha(x): return hashlib.sha256(x).hexdigest()

@lru_cache(None)
def tail(b,c):
    n=b+c;k=min(b,c)
    if abs(b-c)<=1:return F(1)
    term=math.comb(n,k);acc=term
    for j in range(k,0,-1):
        term=term*j//(n-j+1)
        acc+=term
    return min(F(1),F(2*acc,1<<n))
def direct(b,c): # independent oracle: direct binomial sum, no bounds or recurrence
    n=b+c
    return min(F(1),F(2*sum(math.comb(n,j) for j in range(min(b,c)+1)),1<<n))
def points(n,a):
    q=lambda x:(2000*x+n)//(2*n)
    return [x for x in range(n+1) if q(x)==q(a)]
def bounds(n,a,b,mode):
    A=[a] if mode=='integer' else points(n,a)
    B=[b] if mode=='integer' else points(n,b)
    # Enumerate all overlap counts, separately from the published solver.
    vals=[tail(x-z,y-z) for x,y in itertools.product(A,B) for z in range(max(0,x+y-n),min(x,y)+1)]
    return min(vals),max(vals)
def seq(p):
    chosen=set()
    for k,i in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        if 20*(len(p)-k)*p[i]>1:break
        chosen.add(i)
    return chosen
def S(b):
    n=len(b)
    rank=next((k-1 for k in range(1,n+1) if sum(x<=k for x in b)<k),n)
    return {i for i,x in enumerate(b) if x<=rank}
def worker_run(lo,hi,answer):
    m=len(lo); trace=[]
    with tempfile.TemporaryDirectory() as td, subprocess.Popen([sys.executable,'-I',str(D/'worker.py')],cwd=td,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout,selectors.EVENT_READ)
            proc.stdin.write(json.dumps({'lo':lo,'hi':hi})+'\n');proc.stdin.flush()
            L=lo.copy();H=hi.copy()
            for _ in range(m*m+1):
                if not sel.select(timeout=8):
                    proc.kill();raise TimeoutError('worker output timeout')
                msg=json.loads(proc.stdout.readline())
                if set(msg)=={'decisions'}:
                    assert len(msg['decisions'])==len(set(msg['decisions']))
                    proc.stdin.close()
                    assert proc.wait(timeout=5)==0
                    return set(msg['decisions']),trace,L,H
                assert set(msg)=={'i','k'}
                i,k=msg['i'],msg['k']
                assert type(i) is type(k) is int and 0<=i<m and L[i]<=k<H[i]
                a=answer(i,k)
                if a:H[i]=k
                else:L[i]=k+1
                trace.append((i,k,a))
                proc.stdin.write(json.dumps(a)+'\n');proc.stdin.flush()
            proc.kill()
            raise ValueError('work cap')
def fixed(lo,hi,answer,order):
    L=lo.copy();H=hi.copy();trace=[]
    for i in order:
        while L[i]<H[i] and S(L)!=S(H):
            k=(L[i]+H[i])//2
            a=answer(i,k)
            trace.append((i,k,a))
            if a:H[i]=k
            else:L[i]=k+1
        if S(L)==S(H):break
    assert S(L)==S(H)
    return S(L),trace,L,H
def assess(B,P):
    m=len(P); t=[F(1,20*(m-k+1)) for k in range(1,m+1)]
    bin_=lambda p:next((k for k,x in enumerate(t,1) if p<=x),m+1)
    lo,hi=map(list,zip(*(map(bin_,b) for b in B)))
    pbin=list(map(bin_,P))
    assert all(l<=v<=h for l,v,h in zip(lo,pbin,hi))
    truth=seq(P);assert S(pbin)==truth
    # Custodian exposes only a threshold Boolean. Truth uses separate full values.
    ans=lambda i,k:P[i]<=t[k-1]
    def verify(v):
        reported,log,l,h=v
        assert S(l)==S(h)==reported==truth
        assert all(a==ans(i,k) for i,k,a in log)
        return dict(bits=len(log),pairs=len({i for i,k,a in log}),trace=log)
    w=verify(worker_run(lo,hi,ans))
    f=verify(fixed(lo,hi,ans,list(range(m))))
    rng=random.Random(661247)
    counts=[]
    for _ in range(257):
        order=list(range(m));rng.shuffle(order)
        counts.append(verify(fixed(lo,hi,ans,order))['bits'])
    L=lo.copy();H=hi.copy();n=0
    while S(L)!=S(H):
        i=min(S(L)-S(H),key=lambda j:(L[j],j))
        L[i]=H[i]=pbin[i];n+=1
    assert S(L)==truth
    return dict(decisions=m,rejected=sorted(truth),adaptive=w,fixed=f,random_fixed_bits=dict(min=min(counts),median=statistics.median(counts),max=max(counts)),full_record_queries=n)
