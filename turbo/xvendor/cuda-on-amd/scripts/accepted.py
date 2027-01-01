#!/usr/bin/env python3
"""accepted.py ptx mode : print which kernels of a PTX file translate under a membermask mode.
   stdout: comma-separated accepted kernel names; stderr: one line per rejected kernel with the reason."""
import os, sys, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module
from ptxtrans import warp
warp.OPTS['membermask'] = sys.argv[2]
names = re.findall(r'\.entry\s+([\w$]+)', open(sys.argv[1]).read())
ok = []
for n in names:
    try:
        m = parse(open(sys.argv[1]).read()); m.kernels = [k for k in m.kernels if k.name == n]
        emit_module(m); ok.append(n)
    except Unsupported as e:
        print(f'REJECTED {n}: {e}', file=sys.stderr)
print(','.join(ok))
