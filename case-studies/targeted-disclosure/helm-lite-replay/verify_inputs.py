import hashlib,json,pathlib,sys
P=pathlib.Path
d=json.load(open('protocol-lock.json'))
manifest={(x['model'],x['kind']):x for x in json.load(open('objects.json'))}
sha=lambda raw:hashlib.sha256(raw).hexdigest()
canonical=lambda x: json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def check(ok,why):
    if not ok: raise ValueError(why)
def read(model,file):
    meta=manifest[model,file]
    raw=P(meta['filename']).read_bytes()
    check(sha(raw)==meta['sha256'],(model,file,'hash mismatch'))
    return json.loads(raw)
screen_hash={z['model']:z['run_spec_sha256'] for z in d['screen'] if z['eligible']}
base_data=None
base_protocol=None
result={}
issues=[]
for x in d['roster']:
    model=x['model']
    try:
        check(manifest[model,'run_spec.json']['sha256']==screen_hash[model],(model,'screen metadata changed'))
        spec=read(model,'run_spec.json')
        state=read(model,'scenario_state.json')
        rows=read(model,'per_instance_stats.json')
        check(spec['name']==x['run'],(model,'run identity'))
        check(spec['adapter_spec']==state['adapter_spec'],(model,'adapter spec mismatch'))
        check(spec['adapter_spec']['method']=='multiple_choice_joint',(model,'method mismatch'))
        protocol={k:spec[k] for k in ('scenario_spec','metric_specs','data_augmenter_spec')}
        protocol['adapter_spec']={k:v for k,v in spec['adapter_spec'].items() if k not in ('model','model_deployment')}
        if base_protocol is None: base_protocol=protocol
        if base_protocol!=protocol:
            diffs=sorted(k for k in set(base_protocol['adapter_spec'])|set(protocol['adapter_spec']) if base_protocol['adapter_spec'].get(k)!=protocol['adapter_spec'].get(k))
            raise ValueError((model,'non-identical protocol',diffs,[k for k in protocol if k!='adapter_spec' and base_protocol[k]!=protocol[k]]))
        states={}
        for s in state['request_states']:
            i=s['instance']
            check(i['split']=='test' and s['train_trial_index']==0 and not s['prompt_truncated'],(model,'split/trial/truncation'))
            check(s['num_train_instances']==5,(model,'expected five examples'))
            check(i['id'] not in states,(model,'duplicate ID'))
            semantic={k:i[k] for k in ('input','references','split')}
            check(isinstance(s['request']['prompt'], str),(model,'missing rendered prompt'))
            states[i['id']]=(sha(canonical(semantic)),(s['output_mapping'],sha(s['request']['prompt'].encode())))
        check(len(states)==500 and len({k for k,_ in states.values()})==500,(model,'coverage/uniqueness'))
        mapping={k:details for k,details in states.values()}
        if base_data is None: base_data=mapping
        check(base_data==mapping,(model,'different question/reference or output mapping'))
        values={}
        check(len(rows)==500,(model,'exact metric coverage'))
        for row in rows:
            ID=row['instance_id']
            check(ID in states and row['train_trial_index']==0,(model,'metric provenance'))
            key=states[ID][0]
            check(key not in values,(model,'duplicate metric'))
            scores=[s for s in row['stats'] if s['name']=={'name':'exact_match','split':'test'}]
            check(len(scores)==1,(model,'metric identity'))
            s=scores[0]
            value=s['sum']
            check(s['count']==1 and value in [0,1] and all(s[k]==value for k in ('min','max','mean')),(model,'non-binary or aggregate'))
            values[key]=int(value)
        check(set(values)==set(base_data),(model,'unequal metric identity sets'))
        result[model]=[values[k] for k in sorted(base_data)]
    except (ValueError,KeyError,TypeError) as ex:
        issues.append(str(ex))
if issues:
    print('Ineligible under frozen protocol; no paired test or policy replay.')
    for e in issues: print(e)
    sys.exit(1)
contents={'protocol_sha256':sha(P('protocol-lock.json').read_bytes()),'key_order':sorted(base_data),'binary_outcomes':result}
P('aligned-oracle-private.json').write_bytes(canonical(contents)+b'\n')
print('eligible: eight runs, 500 common canonical test items, exact binary score and no truncation')
