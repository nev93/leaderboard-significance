#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$here/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
cd "$tmp"
py=${PYTHON:-python}
"$py" "$here/audit.py" "$repo" > paired-audit.json
cp paired-audit.json output.json
"$py" "$here/verify.py"
"$py" "$here/holm_disclosure.py" > holm-output.json
"$py" "$here/verify_full.py"
"$py" -B "$here/sealed_replay.py"
"$py" "$here/synthetic_limits.py"
diff -u "$here/expected-summary.json" holm-output.json
"$py" - <<'PY'
import json
rows=json.load(open('holm-output.json'))
for mode in ('integer','rounded'):
    s=[r for r in rows if r['channel']==mode]
    counts={k:sum(r[k] for r in s) for k in ('full','fixed_order','lower_first','pivot','offline_minimum')}
    print(mode, counts)
PY
