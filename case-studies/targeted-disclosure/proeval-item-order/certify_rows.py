from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import csv, hashlib, itertools, json, math, pathlib, random, statistics
csv.field_size_limit(16_000_000)
P=pathlib.Path
D=json.loads(P("protocol.json").read_text())
A=Fraction(1,20)
@lru_cache(maxsize=150000)
def _p(n,k):
    if n-2*k<=1:return Fraction(1)
    if k==0:return Fraction(2,1<<n)
    term=tail=1
    for j in range(1,k+1):
        term=term*(n-j+1)//j
        tail+=term
    return Fraction(2*tail,1<<n)
def mc(b,c):return _p(b+c,min(b,c))
def unknown(b,c,r):
    a,d=max(b,c),min(b,c)
    return mc(a+r,d),mc(a,d+min(r,a-d))
def known(b,c,r,s,t):
    # Bounds on residual overlap given exact residual success totals.
    hi,lo=min(s,t),max(0,s+t-r)
    return mc(b+s-hi,c+t-hi),mc(b+s-lo,c+t-lo)
def rejected(p):
    R=[]
    for k,j in enumerate(sorted(range(len(p)),key=lambda i:(p[i],i))):
        if p[j]*(len(p)-k)>A: break
        R.append(j)
    return sorted(R)
def test_bounds():
    checked=0
    for b,c,r in itertools.product(range(7),range(7),range(8)):
        # Independent Fraction formula; enumerate every completion.
        def full(x,y):
            N=x+y
            return min(Fraction(1),Fraction(2*sum(math.comb(N,k) for k in range(min(x,y)+1)),1<<N))
        Q=[full(b+u,c+v) for u in range(r+1) for v in range(r-u+1)]
        assert unknown(b,c,r)==(min(Q),max(Q))
        checked+=1
        for s,t in itertools.product(range(r+1),repeat=2):
            Q=[full(b+s-j,c+t-j) for j in range(max(0,s+t-r),min(s,t)+1)]
            assert known(b,c,r,s,t)==(min(Q),max(Q))
            checked+=1
    return checked
S,T=D["source_models"],D["target_models"]
pairs=list(itertools.combinations(range(len(T)),2))
def load(dataset,N):
    with open(dataset+".csv",newline="",encoding="utf-8-sig") as fp:
        rd=csv.DictReader(fp)
        assert len(rd.fieldnames)==len(set(rd.fieldnames))
        fields=["label_"+m for m in S+T]
        assert set(fields)<=set(rd.fieldnames)
        out={}
        for r in rd:
            k=int(r["index"])
            assert k not in out
            values=tuple(Decimal(r[f]) for f in fields)
            assert all(v.is_finite() and v in (0,1) for v in values)
            out[k]=tuple(1-int(v) for v in values)
    assert list(sorted(out))==list(range(N))
    return [out[i] for i in range(N)]
def solve(order,rows,H,R):
    n=len(rows)
    sums=[[0]*len(T)]
    bs=[[0]*len(pairs)];cs=[[0]*len(pairs)]
    for k in order:
        X=rows[k]
        sums.append([u+v for u,v in zip(sums[-1],X)])
        bs.append([z+int(X[i] and not X[j]) for z,(i,j) in zip(bs[-1],pairs)])
        cs.append([z+int(X[j] and not X[i]) for z,(i,j) in zip(cs[-1],pairs)])
    def cert(k,margins):
        BB=[]
        for idx,(i,j) in enumerate(pairs):
            b,c=bs[k][idx],cs[k][idx]
            r=n-k
            BB.append(known(b,c,r,H[i]-sums[k][i],H[j]-sums[k][j]) if margins else unknown(b,c,r))
        a,d=rejected([x[0] for x in BB]),rejected([x[1] for x in BB])
        assert set(d)<=set(R)<=set(a)
        return a==d
    ans=[]
    for margins in (False,True):
        L,U=-1,n
        assert cert(U,margins)
        while U-L>1:
            k=(L+U)//2
            if cert(k,margins):U=k
            else:L=k
        assert cert(U,margins) and (U==0 or not cert(U-1,margins))
        ans.append(U)
    return ans
def run():
    result={"protocol_sha256":hashlib.sha256(P("protocol.json").read_bytes()).hexdigest(),"bounds_tests":test_bounds(),"results":{}}
    for name,N in D["datasets"].items():
        data=load(name,N)
        rows=[r[len(S):] for r in data]
        sums=[sum(col) for col in zip(*rows)]
        # Independent full pair counts via intersection and bitwise Hamming identities.
        hits=[sum(bit<<k for k,bit in enumerate(col)) for col in zip(*rows)]
        full=[]
        for i,j in pairs:
            o=(hits[i]&hits[j]).bit_count()
            B,C=sums[i]-o,sums[j]-o
            full.append(min(Fraction(1),Fraction(2*sum(math.comb(B+C,k) for k in range(min(B,C)+1)),1<<(B+C))))
        # Independent Holm endpoint: sort a (p, label) table and cross multiply.
        truth=[]
        for rank,(q,label) in enumerate(sorted((v,k) for k,v in enumerate(full))):
            if 20*(len(full)-rank)*q.numerator>q.denominator:break
            truth.append(label)
        truth.sort()
        order=sorted(range(N),key=lambda i:(-min(sum(data[i][:len(S)]),len(S)-sum(data[i][:len(S)])),i))
        source=solve(order,rows,sums,truth)
        trials=[]
        for seed in range(20261207,20261239):
            control=list(range(N));random.Random(seed).shuffle(control)
            trials.append(solve(control,rows,sums,truth))
        entry={"items":N,"full_holm_rejections":len(truth),"source_order_prefix":source,"random_min":[min(c) for c in zip(*trials)],"random_median":[statistics.median(c) for c in zip(*trials)],"random_max":[max(c) for c in zip(*trials)],"random_at_or_below_source":[sum(r[k]<=source[k] for r in trials) for k in (0,1)],"raw_sha256":hashlib.sha256(P(name+".csv").read_bytes()).hexdigest()}
        result["results"][name]=entry
        print(name,entry,flush=True)
    if P("expected.json").exists():
        assert result==json.loads(P("expected.json").read_text()),"differs from expected"
    P("result.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":run()
