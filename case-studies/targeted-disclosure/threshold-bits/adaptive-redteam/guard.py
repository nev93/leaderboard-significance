"""Adaptive threshold guard and a parametric stress test. Standard library only."""
import itertools,random,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from check import policy, signs, independently_verify

def guarded(lo,hi,ask,*,frontier_budget=None):
    L=lo.copy();H=hi.copy();T=[];m=len(L)
    cap=m if frontier_budget is None else frontier_budget
    assert cap>=0 and all(1<=l<=h<=m+1 for l,h in zip(L,H))
    max_bits=cap+sum((h-l).bit_length() for l,h in zip(L,H))
    for _ in range(max_bits+1):
        guaranteed=signs(H);possible=signs(L)
        if guaranteed==possible:return guaranteed,T,(L,H)
        pool=possible-guaranteed
        if len(T)<cap:
            k=len(guaranteed)+1
            i=min((j for j in pool if L[j]<=k<H[j]),key=lambda j:(L[j],H[j],j))
        else:
            i=min(pool,key=lambda j:(L[j],j))
            k=(L[i]+H[i])//2
        assert L[i]<=k<H[i]
        y=ask(i,k)
        T.append((i,k,y))
        if y:H[i]=k
        else:L[i]=k+1
    raise AssertionError("question bound")

def ladder(m,d):
    """Valid rectangular bins. d distractors; m-d true rejections."""
    assert 2<=d<m
    r=m-d
    L=[1]*d+list(range(1,r+1))
    H=[m]*d+[m+1]*r
    truth=[m]*d+list(range(1,r+1))
    return L,H,truth

def stress(m,d):
    L,H,t=ladder(m,d)
    oracle=lambda i,k:t[i]<=k
    found={};r=m-d
    for name,method in (('first_frontier',lambda a,b,o:policy(a,b,o,'next')),
                        ('adaptive_midpoint',lambda a,b,o:guarded(a,b,o,frontier_budget=0)),('guarded',guarded)):
        R,T,_=method(L,H,oracle)
        independently_verify(L,H,T,t,R)
        assert R==set(range(d,m))
        found[name]=len(T)
    witness=[(i,r+1,False) for i in range(d)]+[(i,t[i],True) for i in range(d,m)]
    independently_verify(L,H,witness,t,set(range(d,m)))
    # With any one coordinate never asked, change it alone and the verdict differs.
    for i in range(m):
        z=t.copy()
        z[i]=(r+1 if i>=d else 1)
        # Rejected pairs can instead take bin m+1.
        if i>=d:z[i]=m+1
        assert signs(z)!=signs(t) and L[i]<=z[i]<=H[i]
    assert found['first_frontier']==(r+1)*d+r
    return dict(m=m,d=d,min_certificate=m,**found)

def main():
    rng=random.Random(29183)
    for _ in range(450):
        m=rng.randint(1,5)
        z=[sorted(rng.choices(range(1,m+2),k=3)) for i in range(m)]
        L,t,H=map(list,zip(*z)); ask=lambda i,k:t[i]<=k
        expected,control,_=policy(L,H,ask,'next')
        R,T,(l,h)=guarded(L,H,ask)
        independently_verify(L,H,T,t,R)
        assert R==expected
        assert T[:m]==control[:m]
        assert all(signs(x)==R for x in itertools.product(*(range(a,b+1) for a,b in zip(l,h))))
    for m in (8,16,24,40,64):
        print(json.dumps(stress(m,m//2)),flush=True)
if __name__=='__main__':main()
