#!/usr/bin/env python3
"""Cross-check the binary decoder against llvm-objdump on the same code object:
instruction boundaries, raw words and mnemonic must agree for every instruction of every kernel."""
import re, sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amd2ptx.elfco import CodeObject
from amd2ptx.decode import decode, DecodeError
co_path, dump_path = sys.argv[1], sys.argv[2]
co = CodeObject(open(co_path, 'rb').read())
text = co.sections['.text']; code = co.data[text['off']:text['off'] + text['size']]; base = text['addr']
gold = []                                       # (addr, mnemonic, words)
for line in open(dump_path):
    m = re.match(r'\s+(\S+)(?:\s+[^/]*)?//\s*([0-9A-F]+):\s*((?:[0-9A-F]{8}\s*)+)', line)
    if m:
        mn = re.sub(r'_e(32|64)$', '', m.group(1))
        gold.append((int(m.group(2), 16), mn, tuple(int(w, 16) for w in m.group(3).split())))
ok = bad = skipped = 0
for addr, mn, words in gold:
    if mn in ('s_nop', 's_code_end'): skipped += 1; continue     # padding
    try: I = decode(code, addr - base, base)
    except DecodeError as e: print("DECODE FAIL", hex(addr), mn, e); bad += 1; continue
    mine = re.sub(r'_e(32|64)$', '', I.name)
    if I.words != words or mine != mn:
        print("MISMATCH", hex(addr), "objdump:", mn, [hex(w) for w in words], "mine:", I.name, [hex(w) for w in I.words]); bad += 1
    else: ok += 1
print(f"decoder vs llvm-objdump: {ok} identical, {bad} mismatches, {skipped} padding skipped")
sys.exit(1 if bad else 0)
