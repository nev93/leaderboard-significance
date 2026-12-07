import json, runpy, sys
from pathlib import Path
ns=runpy.run_path(str(Path(__file__).parent.parent / 'check.py'))
obj=json.loads(sys.stdin.readline())
assert set(obj)=={'lo','hi'}
def ask(i,k):
    print(json.dumps({'i':i,'k':k}),flush=True)
    a=json.loads(sys.stdin.readline())
    assert type(a) is bool
    return a
res, trace, end=ns['policy'](obj['lo'],obj['hi'],ask,'next')
print(json.dumps({'decisions':sorted(res)}),flush=True)
