#!/usr/bin/env python3
"""Generate shim/stubs.cpp (one printing stub per exported symbol of the real libamdhip64 that shim.cpp does
not implement) and shim/shim.map (the same symbol versions as the real library, so binaries linked
against hip_4.2 ... hip_7.2 symbols resolve)."""
import re, os
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shim')
real = [l.split() for l in open(os.path.join(root, 'real_exports.txt'))]
src = open(os.path.join(root, 'shim.cpp')).read()
impl = set(re.findall(r'API\([^,]+, (\w+)\)', src)) | set(re.findall(r'extern "C" __attribute__\(\(visibility\("default"\)\)\) [\w\*]+ (\w+)\(', src))
by_ver = {}
stubs = ['#include <cstdio>', 'extern "C" int hip_unsupported(const char*);']
for sec, ver, name in real:
    by_ver.setdefault(ver, []).append(name)
    if name not in impl:
        stubs.append(f'extern "C" __attribute__((visibility("default"))) int {name}() {{ return hip_unsupported("{name}"); }}')
open(os.path.join(root, 'stubs.cpp'), 'w').write('\n'.join(stubs) + '\n')
def vkey(v): return tuple(int(x) for x in v.split('_')[1].split('.'))
with open(os.path.join(root, 'shim.map'), 'w') as f:
    for v in sorted(by_ver, key=vkey):
        f.write(f'{v} {{\n global:\n' + ''.join(f'  {n};\n' for n in sorted(set(by_ver[v]))) + ' local:\n  *;\n};\n')
missing = sorted(n for n in impl if n not in {r[2] for r in real})
print(f"{len(impl)} implemented, {len(real) - len([r for r in real if r[2] in impl])} stubs; implemented but not exported by the real library: {missing}")
