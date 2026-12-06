"""Fixed descriptive protocol for comparing evidence channels on the archived snapshot."""
import csv, hashlib, itertools, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binom

BENCHES=('arc','hellaswag','winogrande','gsm8k')
K=40
TAG='paired-disclosure-1'
ALPHA=.05

def round_unit(a,n):
    return (2000*a+n)//(2*n)  # tenths of a percentage point, half up

def p(m,d):
    return np.where(d<=1,1.0,np.minimum(1,2*binom.cdf((m-d)//2,m,.5)))

def kind(lo,hi):
    return 'below' if hi<ALPHA else 'not_below' if lo>=ALPHA else 'ambiguous'

def score_pair(x,y):
    n=len(x); a,b=int(x.sum()),int(y.sum()); d=abs(a-b)
    m1,m2=int(np.count_nonzero((x==1)&(y==0))),int(np.count_nonzero((x==0)&(y==1)))
    assert abs(m1-m2)==d
    pm=float(p(m1+m2,d))
    get=lambda A,B:(p(abs(A-B),abs(A-B)),p(np.minimum(A+B,2*n-A-B),abs(A-B)))
    lo,hi=get(a,b)
    pool=np.arange(n+1)
    va=pool[round_unit(pool,n)==round_unit(a,n)]
    vb=pool[round_unit(pool,n)==round_unit(b,n)]
    cl,ch=get(va[:,None],vb[None,:])
    clo,chi=float(cl.min()),float(ch.max())
    assert all(u<=v+1e-13 for u,v in zip((clo,lo,pm,hi),(lo,pm,hi,chi))), (n,a,b,m1,m2,clo,lo,pm,hi,chi)
    return {'n':n,'totals':[a,b],'rounded':[int(round_unit(a,n)),int(round_unit(b,n))],
            'discordants':[m1,m2],'p':pm,'p_bounds_rounded':[clo,chi],
            'p_bounds_integer':[float(lo),float(hi)],'verdict_rounded':kind(clo,chi),'verdict_integer':kind(lo,hi),
            'verdict_paired':kind(pm,pm)}

def run(repo):
    snap=repo/'data/snapshot'
    with (repo/'results/replication_kotawala_pairs.csv').open() as f:
        exclude={row[field].casefold() for row in csv.DictReader(f) for field in ('model_1','model_2')}
    with (snap/'models.csv').open() as f:
        meta={r['eval_name']:r for r in csv.DictReader(f)}
    results={}; data_digests={}; pairs={}
    for bench in BENCHES:
        file=snap/f'{bench}.npz'
        data_digests[bench]=hashlib.sha256(file.read_bytes()).hexdigest()
        z=np.load(file,allow_pickle=False); X=z['X']; names=z['models'].tolist()
        assert np.isin(X,[0,1]).all()
        ids={}
        for i,n in enumerate(names):
            row=meta[n]; key=row['fullname'].casefold()
            if row['in_random']=='True' and key not in exclude and not key.startswith('contamination/'):
                ids.setdefault(key,i)
        assert len(ids)>=2*K
        key=lambda ix:meta[names[ix]]['fullname'].casefold()
        hashed=sorted(ids.values(),key=lambda i:hashlib.sha256((TAG+'|'+key(i)).encode()).digest())[:2*K]
        rank=sorted(ids.values(),key=lambda i:(-int(np.sum(X[i])),key(i)))[:2*K]
        for label,list_ in [('fixed_hash_pairs',hashed),('top_sample_neighbors',rank)]:
            out=[]
            for i,j in zip(list_[::2],list_[1::2]):
                out.append({'models':[key(i),key(j)],**score_pair(X[i],X[j])})
            pairs[f'{bench}:{label}']=out
    for g,rows in pairs.items():
        results[g]={c:dict(Counter(r['verdict_'+c] for r in rows)) for c in ('rounded','integer','paired')}
    print(json.dumps({'protocol':TAG,'K':K,'excluded_ids':sorted(exclude),'hashes':data_digests,'summary':results,'rows':pairs},indent=2))

if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
