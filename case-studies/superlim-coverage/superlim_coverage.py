"""Read public frontend data as JSON-like literals without executing downloaded JS."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,re,itertools

import sys
from urllib.request import urlopen
URL='https://lab.kb.se/leaderboard/_nuxt/results.67b82063.js'
if len(sys.argv)==2:
    B=Path(sys.argv[1]).read_bytes()
else:
    assert len(sys.argv)==1
    with urlopen(URL,timeout=25) as response: B=response.read(1_000_001)
assert len(B)<=1_000_000
assert hashlib.sha256(B).hexdigest()=='2fffc5f835c619d9f6d9d6b38b0d43360cad630b5af80987faefbddd4f0857ca'
t=B.decode()
assert 'function u(a,r,n=""){var l=a;return r.split' in t and '),l||n}' in t
assert 'var d="test",g="alpha"' in t
assert 'typeof f=="number"&&Number.isFinite(f)' in t
# Exact metric map used by frontend, rather than averaging all available metrics.
PAIR=('absabank-imm','argumentation-sentences','dalaj-ged-superlim','supersim-superlim-relatedness','supersim-superlim-similarity','sweanalogy','swediagnostics','swedn','swefaq','swenli','sweparaphrase','swesat-synonyms','swewic','swewinogender','swewinograd')
A={'sweanalogy':'pseudoalpha','swesat-synonyms':'pseudoalpha','swefaq':'pseudoalpha','swedn':'rouge1'}
def deserialize(pos):
    depth=0;quoted=False;escaped=False
    for j in range(pos,len(t)):
        c=t[j]
        if quoted:
            if escaped:escaped=False
            elif c=='\\':escaped=True
            elif c=='"':quoted=False
        elif c=='"':quoted=True
        elif c=='{':depth+=1
        elif c=='}':
            depth-=1
            if depth==0:
                raw=t[pos:j+1]
                raw=re.sub(r'([{,])([A-Za-z_$][\w$]*):',r'\1"\2":',raw)
                raw=re.sub(r'(:-?)\.(?=\d)',r'\g<1>0.',raw)
                return json.loads(raw,parse_float=F)
    raise RuntimeError("unbalanced literal")

tab=[]
for m in re.finditer(r'model:\{model_name:"([^"]+)",model_type:"([^"]+)",[^}]*\},tasks:',t):
    data=deserialize(m.end())
    assert set(data)==set(PAIR),(m[1],set(data)^set(PAIR))
    row={}
    for k in PAIR:
        for split in ('test','dev'):
            val=data[k].get(split,{}).get(A.get(k,'alpha'))
            assert val is None or isinstance(val,(int,F)),(k,val)
            row[split,k]=val
    tab.append((m[1],m[2],row))
assert len(tab)>0 and len({x[0] for x in tab})==len(tab)
mean=lambda v:sum(v,F(0))/max(1,len(v))
def analyze(split):
    T=[(m,k,{label:v for (s,label),v in R.items() if s==split}) for m,k,R in tab]
    old={m:mean([v for v in R.values() if v]) for m,k,R in T}
    new={m:mean([v for v in R.values() if v is not None]) for m,k,R in T}
    old_order=sorted(old,key=lambda j:(-old[j],j))
    new_order=sorted(new,key=lambda j:(-new[j],j))
    affected=[]
    for m,k,R in T:
        z=[c for c,v in R.items() if v==0]
        nonnull=[c for c,v in R.items() if v is not None]
        if z:affected.append(dict(model=m,model_type=k,zeros=z,valid_cells=len(nonnull),old=float(old[m]),new=float(new[m]),old_rank=old_order.index(m)+1,new_rank=new_order.index(m)+1))
    V={m:{k:s for k,s in R.items() if s is not None} for m,_,R in T}
    changed=[]
    for m,n in itertools.combinations(V,2):
        shared=sorted(set(V[m])&set(V[n]))
        if len(shared)<3:continue
        a,b=sum(V[m][k] for k in shared),sum(V[n][k] for k in shared)
        if (a-b)*(old[m]-old[n])<0:changed.append((m,n,shared,float((a-b)/len(shared))))
    return {'rows':len(T),'nonempty_rows':sum(bool(x) for x in V.values()),'affected_rows':affected,'coverage_counts':sorted({len(x) for x in V.values()}),'unequal_coverage_pair_count':sum(set(a)!=set(b) for a,b in itertools.combinations(V.values(),2) if a and b),'total_nonempty_pairs':math.comb(sum(bool(x) for x in V.values()),2),'no_common_tasks':sum(not set(a)&set(b) for a,b in itertools.combinations(V.values(),2) if a and b),'overlap_min3_reversals':len(changed),'reversal_examples':changed[:4],'top_candidates':[(m,len(V[m]),float(old[m])) for m in old_order[:6]]}
import math
out={s:analyze(s) for s in ('dev','test')}
# Exact negative control: zero is a legitimate alpha score, absent is not.
X=[F(1,2),0,None]
assert mean([v for v in X if v])==F(1,2)
assert mean([v for v in X if v is not None])==F(1,4)
assert json.loads(json.dumps(out))==json.loads(Path(__file__).with_name("zero-results.json").read_text())
print(json.dumps(out,indent=2))
