"""Frozen reconstruction: use necessary triangle constraints on shared Hamming distances."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from itertools import combinations
from bisect import bisect_left
from math import comb
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
P=HERE.parent.parent
sys.path.insert(0,str(P/'threshold-bits/helm-four-panel'))
from archive import read_model, holm
from receiver import intervals
from selector import policy,p,signs

def probe(X):
 n=len(X[0]); totals=list(map(sum,X)); nn=len(X)
 pairs=list(combinations(range(nn),2)); idx={ab:i for i,ab in enumerate(pairs)}
 D=[sum(a!=b for a,b in zip(X[i],X[j])) for i,j in pairs]
 ps=[p(d,abs(totals[i]-totals[j])) for d,(i,j) in zip(D,pairs)]
 # Independent exact full-disclosure verdict from directional counts.
 direct=[]
 for i,j in pairs:
  a=sum(x>y for x,y in zip(X[i],X[j]))
  b=sum(x<y for x,y in zip(X[i],X[j]))
  direct.append(min(Fraction(1),Fraction(2*sum(comb(a+b,r) for r in range(min(a,b)+1)),2**(a+b))))
 truth=holm(direct)
 assert ps==direct
 lo,hi,cuts=intervals(n,totals)
 assert policy(lo,hi,lambda i,k:ps[i]<=cuts[k-1],'next')[0]==truth
 tris=[[idx[x] for x in combinations(ijk,2)] for ijk in combinations(range(nn),3)]
 L=[abs(totals[i]-totals[j]) for i,j in pairs]
 H=[min(totals[i]+totals[j],2*n-totals[i]-totals[j]) for i,j in pairs]
 parity=[x%2 for x in L]
 def tighten(i,l,h):
  l=max(L[i],l);h=min(H[i],h)
  l+=(parity[i]-l)%2;h-=(h-parity[i])%2
  assert l<=h
  changed=(l!=L[i] or h!=H[i]);L[i],H[i]=l,h
  return changed
 def close():
  changed=True
  while changed:
   changed=False
   for a,b,c in tris:
    for i,j,k in ((a,b,c),(b,a,c),(c,a,b)):
     changed|=tighten(i,max(L[j]-H[k],L[k]-H[j]),min(H[j]+H[k],2*n-L[j]-L[k]))
 def bin(i,d):
  return bisect_left(cuts,p(d,abs(totals[pairs[i][0]]-totals[pairs[i][1]])))+1
 base=len(policy(lo,hi,lambda i,k:ps[i]<=cuts[k-1],'next')[1]); q=0
 while True:
  close()
  assert all(a<=d<=b for a,d,b in zip(L,D,H))
  lo=[bin(i,d) for i,d in enumerate(L)];hi=[bin(i,d) for i,d in enumerate(H)]
  certain,possible=signs(hi),signs(lo)
  if certain==possible:
   assert certain==truth
   return {'items':n,'decisions':len(pairs),'rejections':len(truth),'baseline':base,'triangle':q}
  pool=possible-certain;k=len(certain)+1
  el=[i for i in pool if lo[i]<=k<hi[i]]
  if el:i=min(el,key=lambda j:(lo[j],hi[j],j))
  else:i=min(j for j in pool if lo[j]<hi[j]);k=lo[i]
  yes=ps[i]<=cuts[k-1]
  bounds=[d for d in range(L[i],H[i]+1,2) if (bin(i,d)<=k)==yes]
  assert bounds
  tighten(i,min(bounds),max(bounds));q+=1
  assert q<=len(pairs)**2

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--cache',type=Path,required=True,help='Directory for pinned MMLU files')
 args=parser.parse_args()
 root=P/'threshold-bits/helm-four-panel'
 roster=json.loads((root/'sources.json').read_text())
 result={}
 tasks=['abstract_algebra','econometrics','college_chemistry','computer_security']
 for name in tasks:
  spec=roster[name];cache=args.cache/name
  cache.mkdir(parents=True,exist_ok=True)
  with ThreadPoolExecutor(6) as pool:
   rows=list(pool.map(lambda row:read_model(cache,row),spec['roster']))
  keys=sorted(rows[0][0])
  assert all(v[0]==rows[0][0] and set(v[1])==set(keys) for v in rows)
  assert len({x[0] for x in rows[0][0].values()})==len(keys)
  result[name]=probe([[t[1][k] for k in keys] for t in rows]); print(name,result[name],flush=True)
 ob=P/'helm-lite-replay'
 for step in ('download.py','verify_inputs.py'):
  subprocess.run([sys.executable,step],cwd=ob,check=True)
 z=json.loads((ob/'aligned-oracle-private.json').read_text())
 roster=json.loads((ob/'protocol-lock.json').read_text())['roster']
 result['openbookqa']=probe([z['binary_outcomes'][m['model']] for m in roster])
 print('openbookqa',result['openbookqa'])
 if result!=json.loads((HERE/'expected.json').read_text()):
  raise SystemExit('Replay differs from committed results')
 print('All 292 full-data decisions and five query counts verified.')
