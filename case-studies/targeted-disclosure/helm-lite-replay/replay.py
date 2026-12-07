import fractions as F, functools as fn, hashlib, itertools, json, math, pathlib, random, subprocess, sys
P=pathlib.Path
alpha=F.Fraction(1,20)
@fn.lru_cache(None)
def mc(b,c):
    n=b+c
    if b==c:return F.Fraction(1)
    j=min(b,c)
    return min(F.Fraction(1),F.Fraction(2*sum(math.comb(n,i) for i in range(j+1)),2**n))
def bounds(n,a,b):
    p=[mc(a-j,b-j) for j in range(max(0,a+b-n),min(a,b)+1)]
    return min(p),max(p)
def reject(vals):
    out=[]
    for i,j in enumerate(sorted(range(len(vals)),key=lambda j:(vals[j],j))):
        if vals[j]*(len(vals)-i)>alpha:break
        out.append(j)
    return sorted(out)
def sets(B):
    return reject([lo for lo,_ in B]),reject([hi for _,hi in B])
def run(B,order,query):
    B=list(B);remaining=set(range(len(B)));requests=[]
    while True:
        Rlo,Rhi=sets(B)
        if Rlo==Rhi:return Rlo,requests
        assert set(Rhi)<=set(Rlo) and remaining
        if order is None:
            j=min(set(Rlo)-set(Rhi),key=lambda j:(B[j][0],j))
        else:j=next(k for k in order if k in remaining)
        assert j in remaining
        b,c=query(j)
        val=mc(b,c)
        assert B[j][0]<=val<=B[j][1]
        B[j]=(val,val);remaining.remove(j)
        requests.append([j,b,c])
def worker():
    payload=json.loads(sys.stdin.readline())
    assert set(payload)=={'n','margins','pairs','mode'}
    margins=payload['margins'];pairs=payload['pairs']
    B=[bounds(payload['n'],margins[a],margins[b]) for a,b in pairs]
    def query(j):
        print(json.dumps({'pair':j}),flush=True)
        return json.loads(sys.stdin.readline())
    mode=payload['mode']
    assert mode in ('adaptive','fixed')
    result,trace=run(B,None if mode=='adaptive' else list(range(len(B))),query)
    print(json.dumps({'decisions':result,'transcript':trace}),flush=True)
def sign_tail(b,c):
    n=b+c
    numer=sum(math.comb(n,i) for i in range(min(b,c)+1))*2
    return (min(numer,1<<n),1<<n)
def independent(counts):
    from functools import cmp_to_key
    Q=[sign_tail(*x) for x in counts]
    def cmp(i,j):
        a,b=Q[i];c,d=Q[j]
        return (a*d>c*b)-(a*d<c*b) or (i>j)-(i<j)
    R=[]
    for rank,k in enumerate(sorted(range(len(Q)),key=cmp_to_key(cmp))):
        a,b=Q[k]
        if 20*(len(Q)-rank)*a>b:break
        R.append(k)
    return sorted(R)
def evaluate():
    doc=json.loads(P('protocol-lock.json').read_text())
    x=json.loads(P('aligned-oracle-private.json').read_text())
    assert hashlib.sha256(P('protocol-lock.json').read_bytes()).hexdigest()==x['protocol_sha256']
    models=[m['model'] for m in doc['roster']]
    X=[x['binary_outcomes'][m] for m in models]; n=len(x['key_order'])
    assert n==500 and all(len(y)==n for y in X)
    pairs=list(itertools.combinations(range(len(models)),2))
    assert [[models[i],models[j]] for i,j in pairs]==doc['pairs']
    margins=list(map(sum,X));B=[bounds(n,margins[i],margins[j]) for i,j in pairs]
    counts=[(sum(a==1 and b==0 for a,b in zip(X[i],X[j])),sum(a==0 and b==1 for a,b in zip(X[i],X[j]))) for i,j in pairs]
    truth=independent(counts)
    summary={'protocol_sha256':x['protocol_sha256'],'models':len(X),'items':n,'pairs':len(pairs),'verified_reject_count':len(truth)}
    for mode in ('adaptive','fixed'):
        with subprocess.Popen([sys.executable,'-I',__file__,'--worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
            p.stdin.write(json.dumps(dict(n=n,margins=margins,pairs=pairs,mode=mode))+'\n');p.stdin.flush()
            T=[]
            for attempt in range(len(pairs)+1):
                line=p.stdout.readline()
                assert line,('worker closed before certification',p.poll())
                z=json.loads(line)
                if 'decisions' in z:
                    assert set(z)=={'decisions','transcript'} and z['decisions']==truth and z['transcript']==T
                    break
                assert set(z)=={'pair'} and type(z['pair']) is int
                j=z['pair'];assert 0<=j<len(pairs) and j not in {q[0] for q in T}
                b,c=counts[j];T.append([j,b,c]);p.stdin.write(json.dumps([b,c])+'\n');p.stdin.flush()
            else:raise AssertionError('unbounded requests')
            p.stdin.close()
            assert p.wait(timeout=3)==0
        # Red-team the full sequence with exact admissibility and shortest-stop replay.
        again,trace=run(B,None if mode=='adaptive' else list(range(len(pairs))),counts.__getitem__)
        assert again==truth and trace==T
        summary[mode+'_exact_requests']=len(T)
        summary[mode+'_trace_hash']=hashlib.sha256(json.dumps(T,separators=(',',':')).encode()).hexdigest()
    rng=random.Random(20261207); tally={}
    for _ in range(1000):
        O=list(range(len(pairs)));rng.shuffle(O)
        rnd,log=run(B,O,counts.__getitem__);assert rnd==truth
        tally[len(log)]=tally.get(len(log),0)+1
    summary['random_fixed_order_histogram']=dict(sorted(tally.items()))
    summary['random_fixed_median']=(sorted(k for k,v in tally.items() for _ in range(v))[499]+sorted(k for k,v in tally.items() for _ in range(v))[500])/2
    summary['fixed_minus_adaptive']=summary['fixed_exact_requests']-summary['adaptive_exact_requests']
    if P('expected.json').exists():
        assert json.loads(json.dumps(summary))==json.loads(P('expected.json').read_text()),'differs from committed replay'
    P('result-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    else:evaluate()
