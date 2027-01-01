#!/usr/bin/env python3
"""probe_translator.py KERNELS.ptx -- translate each .entry of a PTX file on its own with the spike translator
(text only: PTX in, LLVM IR out, nothing is executed) and say which ones it accepts and why the others fail."""
import os, re, subprocess, sys, tempfile
ptx = open(sys.argv[1]).read()
tr = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ptx2gcn.py')
starts = [m.start() for m in re.finditer(r'^\.(?:visible\s+)?\.entry|^\.(?:visible\s+)?\.func', ptx, re.M)]
first_entry = re.search(r'^\.(?:visible\s+)?\.entry', ptx, re.M)
# module preamble: everything before the first function/entry (globals, constants)
pre = ptx[:starts[0]] if starts else ''
ok = bad = 0
for i, st in enumerate(starts):
    body = ptx[st:(starts[i + 1] if i + 1 < len(starts) else len(ptx))]
    if '.entry' not in body.split('\n')[0] and '.entry' not in body[:80]:
        continue   # a .func: only reachable through a kernel that calls it
    name = re.search(r'\.entry\s+(\w+)', body).group(1)
    with tempfile.TemporaryDirectory() as d:
        open(d + '/k.ptx', 'w').write(pre + body)
        r = subprocess.run([sys.executable, tr, d + '/k.ptx', '-o', d + '/k.ll'], capture_output=True, text=True)
    msg = (r.stderr.strip().splitlines() or ['ok'])[-1] if r.returncode else 'ok'
    ok += r.returncode == 0
    bad += r.returncode != 0
    print(f'{"OK  " if r.returncode == 0 else "FAIL"} {name:<28} {msg}')
print(f'{ok} translate, {bad} do not')
