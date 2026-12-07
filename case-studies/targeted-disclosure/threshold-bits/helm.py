from pathlib import Path
from itertools import combinations
import json, hashlib
from check import endpoint, p, policy, independently_verify, signs, A
from bisect import bisect_left
import sys
root=Path(sys.argv[1])
def find(f):
    return root/f
protocol=find('protocol-lock.json')
d=json.loads(protocol.read_text())
x=json.loads(find('aligned-oracle-private.json').read_text())
assert hashlib.sha256(protocol.read_bytes()).hexdigest()==x['protocol_sha256']
models=[m['model'] for m in d['roster']]
X=[x['binary_outcomes'][m] for m in models]
assert all(len(y)==500 for y in X)
pairs=list(combinations(range(len(X)),2))
assert [[models[i],models[j]] for i,j in pairs]==d['pairs']
rows=[]
for i,j in pairs:
    a=X[i];b0=X[j]; v=sum(u!=v for u,v in zip(a,b0))
    q=abs(sum(a)-sum(b0))
    rows.append(dict(n=len(a),totals=[sum(a),sum(b0)],discordants=[(v-q)//2,(v+q)//2]))
m=len(rows);ths=[A/(m-k) for k in range(m)]
b=lambda x:bisect_left(ths,x)+1
t=[b(p(sum(r['discordants']),abs(r['discordants'][0]-r['discordants'][1]))) for r in rows]
lo,hi=map(list,zip(*(map(b,endpoint(r,'integer')) for r in rows)))
s,trace,_=policy(lo,hi,lambda i,k:t[i]<=k,'next')
independently_verify(lo,hi,trace,t,s)
L=lo.copy();H=hi.copy();F=[]
while signs(L)!=signs(H):
    i=next(i for i in range(m) if L[i]<H[i])
    k=(L[i]+H[i])//2
    ans=t[i]<=k
    F.append((i,k,ans))
    if ans:H[i]=k
    else:L[i]=k+1
independently_verify(lo,hi,F,t,s)
print(dict(comparisons=m,rejections=len(s),adaptive_bits=len(trace),adaptive_pairs=len({i for i,k,a in trace}),fixed_binary_bits=len(F),fixed_pairs=len({i for i,k,a in F})))

assert m==28 and len(s)==24 and len(trace)==4 and len(F)==13
