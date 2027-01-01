#!/bin/bash
# ON THE RIG: lift every code object in a directory with --keep-going and tabulate why kernels were refused
cd "$(dirname "$0")/.."
for f in "$@"; do PYTHONPATH=. python3 -m amd2ptx --keep-going $f -o /tmp/survey.ptx 2>/dev/null; n=$(grep -c "^.visible .entry" /tmp/survey.ptx); echo "$(basename $f): lifted=$n"; grep "AMD2PTX-UNSUPPORTED" /tmp/survey.ptx | sed 's/.*UNSUPPORTED [^:]*: //'; done
