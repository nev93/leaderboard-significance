from pathlib import Path
import sys,subprocess
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'helm-mmlu')]
from itertools import combinations
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from fractions import Fraction
from check import policy, signs, independently_verify
from experiment import direct, bounds
from guard import guarded
from run import load_run
import json, random

HERE=Path(__file__).resolve().parent
A=Fraction(1,20)
methods=('next','mid','robust','change','last','next-high','pivot-mid','guarded')
def pivot_mid(lo,hi,ask):
    # Fully adaptive after each bit: earliest possible cutoff (as in pivot-full),
    # then split that pair's remaining cutoff interval in half.
    L=lo.copy();H=hi.copy();T=[]
    while True:
        c,p=signs(H),signs(L)
        if c==p:return c,T,(L,H)
        i=min(p-c,key=lambda a:(L[a],a))
        k=(L[i]+H[i])//2
        yes=ask(i,k)
        T.append((i,k,yes))
        if yes:H[i]=k
        else:L[i]=k+1

def evaluate(label,B,P):
    n=len(P); ts=[A/(n-k) for k in range(n)]; b=lambda x:bisect_left(ts,x)+1
    L,H=map(list,zip(*(map(b,row) for row in B))); T=list(map(b,P))
    ref=signs(T); ask=lambda i,k:P[i]<=ts[k-1]
    res={}
    for s in methods:
        v,tr,_=(guarded(L,H,ask) if s=='guarded' else pivot_mid(L,H,ask) if s=='pivot-mid' else policy(L,H,ask,s))
        independently_verify(L,H,tr,T,v)
        assert ref==v
        if s=='next': reference_trace=tr
        if s=='guarded': assert tr==reference_trace
        res[s]=len(tr)
    assert res['guarded']==res['next']
    return dict(panel=label,comparisons=n,rejections=len(ref),**res)

def helm():
    d=HERE.parent/'helm-mmlu'
    lock=json.loads((d/'protocol-lock.json').read_text())
    for sub,roster in lock['roster'].items():
        cache=d/'raw'/sub
        with ThreadPoolExecutor(9) as e: docs=list(e.map(lambda r:load_run(sub,r,cache),roster))
        K=sorted(docs[0][0])
        assert all({x:a[0] for x,a in S.items()}=={x:a[0] for x,a in docs[0][0].items()} for S,_ in docs)
        X=[[W[k][1] for k in K] for W,_ in docs]; totals=list(map(sum,X)); n=len(K)
        order=sorted(range(len(X)),key=lambda i:(-totals[i],i))
        for label,pairs in [('all',list(combinations(range(len(X)),2))),('neighbors',list(zip(order,order[1:])))]:
            P=[direct(sum(u>v for u,v in zip(X[i],X[j])),sum(u<v for u,v in zip(X[i],X[j]))) for i,j in pairs]
            B=[bounds(n,totals[i],totals[j],'integer') for i,j in pairs]
            yield evaluate(sub+':'+label,B,P)
def archive():
    from check import endpoint
    d=json.loads(subprocess.check_output([sys.executable,str(HERE.parent.parent/'audit.py'),str(HERE.parents[3])],timeout=45))
    for name,R in d['rows'].items():
        P=[direct(*r['discordants']) for r in R]
        for mode in ('integer','rounded'):
            yield evaluate(name+':'+mode,[endpoint(r,mode) for r in R],P)
if __name__=='__main__':
    out=[]
    for row in (*helm(),*archive()):
        out.append(row)
        print(json.dumps(row),flush=True)
    (HERE/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')
