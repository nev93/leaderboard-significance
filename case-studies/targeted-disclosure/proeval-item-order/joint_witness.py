from certify_rows import D,S,T,P,pairs,load,mc,rejected
from selective import rounded,edges
import json

def counterfactual(rows,seen,j,R):
    n=len(rows);tail=[i for i in range(n) if i not in seen]
    tot=sum(row[j] for row in rows)
    base=edges(rows)
    vals=[mc(*bc) for bc in base]
    related=[k for k,p in enumerate(pairs) if j in p]
    def apply(up,down):
        track=vals.copy()
        for k in related:
            a,b=pairs[k]
            s,t=base[k]
            other=b if j==a else a
            o=sum(rows[z][other] for z in up)-sum(rows[z][other] for z in down)
            motion=len(up)-len(down)
            if j==a:
                s,t=s+motion-o,t-o
            else:
                s,t=s-o,t+motion-o
            track[k]=mc(s,t)
        return rejected(track)
    best=None
    def test(up,down):
        nonlocal best
        size=len(up)+len(down)
        if not size or best is not None and size>=best[0]:return
        if rounded(tot+len(up)-len(down),n)!=rounded(tot,n):return
        ans=apply(up,down)
        if ans!=R:best=(size,up,down,ans)
    for z in tail:
        test([z],[]) if not rows[z][j] else test([],[z])
    if best is None:
        for other in range(len(T)):
            if j==other:continue
            for anti in (False,True):
                ups=sorted((z for z in tail if not rows[z][j]),key=lambda z:(rows[z][other]^anti,z))
                downs=sorted((z for z in tail if rows[z][j]),key=lambda z:(not (rows[z][other]^anti),z))
                for k in range(n+1):
                    if rounded(k,n)!=rounded(tot,n) or not 0<=k-(tot-sum(rows[z][j] for z in tail))<=len(tail):continue
                    delta=k-tot
                    for s in range(min(len(ups)-max(delta,0),len(downs)-max(-delta,0))+1):
                        test(ups[:s+max(delta,0)],downs[:s+max(-delta,0)])
    if best is None:return None
    size,up,down,ans=best
    assert not(set(up+down)&seen)
    X=[list(r) for r in rows]
    for z in up:assert X[z][j]==0; X[z][j]=1
    for z in down:assert X[z][j]==1; X[z][j]=0
    assert rounded(sum(r[j] for r in X),n)==rounded(tot,n)
    assert rejected([mc(*bc) for bc in edges(X)])==ans!=R
    return {"flips":size,"changed_decisions":[[T[pairs[k][0]],T[pairs[k][1]]] for k in sorted(set(ans)^set(R))]}

doc=json.loads(P('selective_result.json').read_text())['outcomes']
out={}
for name,N in D['datasets'].items():
    data=load(name,N);rows=[r[len(S):] for r in data]
    G=rejected([mc(*bc) for bc in edges(rows)])
    order=sorted(range(N),key=lambda i:(-min(sum(data[i][:len(S)]),len(S)-sum(data[i][:len(S)])),i))
    center=doc[name][2]
    seen=set(order[:center['rows']])
    out[name]={m:counterfactual(rows,seen,T.index(m),G) for m in center['optimal_subset']}
    print(name,center['rows'],out[name],flush=True)
if P('expected-joint.json').exists(): assert out==json.loads(P('expected-joint.json').read_text())
P('joint_result.json').write_text(json.dumps(out,indent=2)+'\n')
