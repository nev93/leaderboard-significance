from experiment import *
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def load_run(subject,row,cache):
    model=row['model']
    def retrieve(k,g):
        file=cache/(model+'__'+k)
        if not file.exists():
            with urllib.request.urlopen(row['base']+'/'+k+'?generation='+g,timeout=25) as f:
                assert f.headers['x-goog-generation']==g,(subject,model,k)
                raw=f.read(20_000_001)
            assert len(raw)<=20_000_000
            file.write_bytes(raw)
        raw=file.read_bytes()
        return json.loads(raw),sha(raw)
    spec,s=retrieve('run_spec.json',row['spec_generation'])
    state,u=retrieve('scenario_state.json',row['objects']['scenario_state.json'])
    scores,v=retrieve('per_instance_stats.json',row['objects']['per_instance_stats.json'])
    assert s==row['spec_digest'] and spec['name']==row['run']
    assert spec['adapter_spec']==state['adapter_spec']
    items={}
    other=set()
    n={'econometrics':114,'abstract_algebra':100}[subject]
    for request in state['request_states']:
        x=request['instance']; i=x['id']
        assert i not in items and i not in other and x['split'] in ('valid','test')
        if x['split']=='valid':
            other.add(i)
            continue
        assert request['train_trial_index']==0 and not request['prompt_truncated']
        items[i]=(sha(canon([x['input'],x['references']])),request['output_mapping'])
    assert len(items)==n and len(set(k for k,m in items.values()))==n,(model,subject,len(items),n)
    values={}
    for score in scores:
        i=score['instance_id']
        if i in other:
            assert not any(x['name']=={'name':'exact_match','split':'test'} for x in score['stats'])
            continue
        assert score['train_trial_index']==0 and i in items
        h,m=items[i]
        a=[x for x in score['stats'] if x['name']=={'name':'exact_match','split':'test'}]
        assert h not in values and len(a)==1
        a=a[0]
        assert a['count']==1 and a['sum'] in (0,1) and all(a[k]==a['sum'] for k in ('min','max','mean'))
        values[h]=(m,int(a['sum']))
    assert len(values)==n
    return values,dict(model=model,run_spec=s,scenario_state=u,per_instance_stats=v)
def run_one(subject,roster):
    cache=D/'raw'/subject;cache.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(9) as e:
        raw=list(e.map(lambda r:load_run(subject,r,cache),roster))
    mapping=lambda a:{k:m for k,(m,v) in a.items()}
    identities=mapping(raw[0][0])
    assert all(mapping(rows)==identities for rows,_ in raw),(subject,'different canonical identities or output mapping')
    n=len(identities)
    X=[[rows[i][1] for i in sorted(identities)] for rows,_ in raw]
    totals=list(map(sum,X));indices=list(range(len(X)))
    order=sorted(indices,key=lambda i:(-totals[i],i))
    out={'items':n,'models':len(X),'objects':[meta for _,meta in raw],'runs':{}}
    families={'all':list(itertools.combinations(indices,2)),'neighbors':list(zip(order,order[1:]))}
    for family,pairs in families.items():
        P=[direct(sum(a>b for a,b in zip(X[i],X[j])),sum(a<b for a,b in zip(X[i],X[j]))) for i,j in pairs]
        for mode in ('integer','rounded'):
            B=[bounds(n,totals[i],totals[j],mode) for i,j in pairs]
            assert all(l<=p<=h for (l,h),p in zip(B,P))
            a=assess(B,P)
            out['runs'][f'{family}:{mode}']=a
            print(subject,family,mode,a['decisions'],len(a['rejected']),a['adaptive']['bits'],a['fixed']['bits'],a['random_fixed_bits'],a['full_record_queries'],flush=True)
    return out

def main():
    spec=json.loads(LOCK.read_text())
    out=dict(protocol_sha256=sha(LOCK.read_bytes()),panels={},failures={})
    for subject,roster in spec['roster'].items():
        try:
            out['panels'][subject]=run_one(subject,roster)
        except Exception as e:
            import traceback
            traceback.print_exc()
            out['failures'][subject]=type(e).__name__+': '+str(e)
    (D/'result.json').write_text(json.dumps(out,indent=2)+'\n')
    assert out['panels'],out['failures']

if __name__=='__main__':
    main()
