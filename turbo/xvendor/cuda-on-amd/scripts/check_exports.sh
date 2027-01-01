#!/bin/bash
# check_exports.sh LIBDIR -- every table row with impl direct/custom must be an exported symbol of the shim,
# every stub row too (so nothing a CUDA program links against is "undefined symbol" at run time).
# Runs on the AMD box next to the built libraries (python3 + nm).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
LIB=${1:-$HERE/lib}
python3 - "$HERE/table/xv_table.tsv" "$LIB" <<'PY'
import subprocess, sys
table, lib = sys.argv[1:3]
rows = [l.rstrip('\n').split('\t') for l in open(table) if not l.startswith('#')][1:]
def exports(so):
    out = subprocess.run(['nm', '-D', '--defined-only', so], capture_output=True, text=True).stdout
    return {l.split()[-1].split('@')[0] for l in out.splitlines() if ' T ' in l}
rt, drv = exports(lib + '/libcudart.so.13'), exports(lib + '/libcuda.so.1')
bad = 0; n = 0
for r in rows:
    kind, api, area, cuda, hip, impl = r[:6]
    if kind != 'func': continue
    have = (rt if api in ('rt', 'reg') else drv)
    n += 1
    if cuda not in have:
        print(f'MISSING export: {api} {cuda} (impl={impl})'); bad += 1
extra = sorted(x for x in rt if not x.startswith(('cuda', '__cuda'))) + sorted(x for x in drv if not x.startswith('cu'))
print(f'checked {n} function rows: {bad} missing; non-table exports: {extra}')
sys.exit(1 if bad else 0)
PY
