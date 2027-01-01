#!/bin/bash
# stage_amd.sh -- (re)build the shim on server2 into /tmp/xvendor-int/m1 and copy the translator, scripts and vocabulary there. No GPU use.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=user@server2; D=/tmp/xvendor-int/m1
ssh $R "mkdir -p $D/{shim,translator,scripts,table,bin,lib}"
scp -q "$HERE"/shim/* $R:$D/shim/ && scp -q -r "$HERE/ptx2gcn.py" "$HERE/ptxtrans" $R:$D/translator/ && scp -q "$HERE"/scripts/*.sh "$HERE"/scripts/*.py $R:$D/scripts/ && scp -q "$HERE/table/xv_table.tsv" $R:$D/table/ && scp -q "$HERE/results/vocab_hipcc.txt" $R:$D/scripts/
ssh $R "cd $D && rm -rf translator/ptxtrans/__pycache__ && ./scripts/build_shim.sh shim lib 2>&1 | grep -v '^-rwx'; ./scripts/check_exports.sh lib"
