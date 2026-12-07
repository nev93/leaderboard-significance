#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$here/../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
py=${PYTHON:-python}
"$py" "$here/../audit.py" "$repo" > "$tmp/paired-audit.json"
"$py" "$here/check.py" "$tmp/paired-audit.json"
if [ "$#" -gt 0 ]; then
    "$py" "$here/helm.py" "$1"
fi
