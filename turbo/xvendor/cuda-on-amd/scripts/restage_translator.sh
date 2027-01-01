#!/bin/bash
# restage_translator.sh -- copy the current translator + shim scripts to the staged tree on server2 (/tmp/xvendor-int/m1) after an edit
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=user@server2; D=/tmp/xvendor-int/m1
ssh $R "rm -rf $D/translator; mkdir -p $D/translator"
scp -q -r "$HERE/ptx2gcn.py" "$HERE/ptxtrans" $R:$D/translator/
scp -q "$HERE"/scripts/*.sh "$HERE"/scripts/*.py $R:$D/scripts/ && scp -q "$HERE/results/vocab_hipcc.txt" $R:$D/scripts/
ssh $R "rm -rf $D/translator/ptxtrans/__pycache__"
