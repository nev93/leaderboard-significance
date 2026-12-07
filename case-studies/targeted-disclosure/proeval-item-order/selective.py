from certify_rows import D,S,T,P,pairs,known,load,mc,rejected
from fractions import Fraction
from functools import lru_cache
import hashlib,itertools,json,random,statistics

def rounded(k,n):return (200*k+n)//(2*n)
def edges(X):
    return [(sum(a[i] and not a[j] for a in X),sum(a[j] and not a[i] for a in X)) for i,j in pairs]

def run_case(data,rows,R,k,order):
    n=len(rows);nr=n-k
    overall=tuple(map(sum,zip(*rows)))
    opened=[rows[j] for j in order[:k]]
    prefix=tuple(map(sum,zip(*opened))) if k else (0,)*len(T)
    fail=lambda a,x: (rounded(x,n)==rounded(a,n))
    initial=tuple((min(y for y in range(a,n+1) if fail(t,y) and 0<=y-a<=nr)-a,max(y for y in range(a,n+1) if fail(t,y) and 0<=y-a<=nr)-a) for a,t in zip(prefix,overall))
    actual=tuple(a-b for a,b in zip(overall,prefix))
    assert all(lo<=x<=hi for x,(lo,hi) in zip(actual,initial))
    E=edges(opened)
    @lru_cache(None)
    def panel_edge(z,u,v):
        b,c=E[z]
        cand=[known(b,c,nr,s,t) for s in range(u[0],u[1]+1) for t in range(v[0],v[1]+1)]
        return min(lo for lo,_ in cand),max(hi for _,hi in cand)
    @lru_cache(None)
    def decision(state):
        B=[panel_edge(z,state[i],state[j]) for z,(i,j) in enumerate(pairs)]
        L,H=rejected([x[0] for x in B]),rejected([x[1] for x in B])
        assert set(H)<=set(L)
        return L,H
    def sub(state,j,v):
        return state[:j]+((v,v),)+state[j+1:]
    def cost(state,policy):
        trace=[]
        while True:
            u,v=decision(state)
            assert set(v)<=set(R)<=set(u)
            if u==v:return trace
            C=[idx for idx in range(len(T)) if state[idx][0]<state[idx][1]]
            assert C
            if policy=="greedy":
                def crit(j):
                    values=[]
                    for y in range(state[j][0],state[j][1]+1):
                        a,b=decision(sub(state,j,y))
                        values.append(len(a)-len(b))
                    return max(values),Fraction(sum(values),len(values)),j
                j=min(C,key=crit)
            else:j=next(i for i in policy if i in C)
            trace.append(j);state=sub(state,j,actual[j])
    # Exhaust all possible reveal sets using true counts only for the
    # explicitly hindsight-only comparator. Collapse already exact margins.
    active=[i for i,(l,u) in enumerate(initial) if l!=u]
    ok=[]
    for m in range(1<<len(active)):
        ids=[active[j] for j in range(len(active)) if m>>j&1]
        state=initial
        for j in ids:state=sub(state,j,actual[j])
        u,v=decision(state)
        assert set(v)<=set(R)<=set(u)
        if u==v:ok.append(ids)
    minimum=min(map(len,ok)) if ok else None
    info={'rows':k,'oracle_min':minimum,'num_optimal_subsets':sum(len(x)==minimum for x in ok)}
    if minimum is not None:
        greedy=cost(initial,"greedy")
        lex=cost(initial,range(len(T)))
        assert minimum<=len(greedy) and minimum<=len(lex)
        rng=random.Random(20261207)
        v=[]
        for _ in range(32):
            o=list(range(len(T)));rng.shuffle(o);v.append(len(cost(initial,o)))
        info.update(greedy=len(greedy),greedy_models=[T[j] for j in greedy],lex=len(lex),random_median=statistics.median(v),random_min=min(v),random_max=max(v),optimal_subset=[T[j] for j in next(x for x in ok if len(x)==minimum)])
    return info
def main():
    cfg=json.loads(P('selective_protocol.json').read_text())
    doc={'lock_sha256':hashlib.sha256(P('selective_protocol.json').read_bytes()).hexdigest(),'outcomes':{}}
    for name,N in D['datasets'].items():
        data=load(name,N);rows=[r[len(S):] for r in data]
        R=rejected([mc(b,c) for b,c in edges(rows)])
        order=sorted(range(N),key=lambda i:(-min(sum(data[i][:len(S)]),len(S)-sum(data[i][:len(S)])),i))
        a,b=cfg['endpoints'][name]
        g=[]
        for q in range(5):
            g.append(run_case(data,rows,R,a+(b-a)*q//4,order))
            print(name,g[-1],flush=True)
        doc['outcomes'][name]=g
    if P('expected-selective.json').exists(): assert doc==json.loads(P('expected-selective.json').read_text())
    P('selective_result.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
