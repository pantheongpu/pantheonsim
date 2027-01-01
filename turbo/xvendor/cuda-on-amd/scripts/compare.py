#!/usr/bin/env python3
"""compare.py [nv_dir amd_dir] : byte-for-byte compare of per-case outputs from the two vendors."""
import os, sys, struct
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
nv = sys.argv[1] if len(sys.argv) > 1 else f'{H}/out_nv'
am = sys.argv[2] if len(sys.argv) > 2 else f'{H}/out_amd'
INFO = {'warpid_b256', 'warpid_b96', 'ub_div', 'info_shfl_p48', 'info_shfl_p33', 'hang_div_full'}    # not comparable by definition (see report)
ok = bad = 0
for f in sorted(os.listdir(nv)):
    if not f.endswith('.bin'):
        continue
    c = f[:-4]
    if not os.path.exists(f'{am}/{f}'):
        print(f'{c:18s} MISSING on amd'); bad += 1; continue
    a, b = open(f'{nv}/{f}', 'rb').read(), open(f'{am}/{f}', 'rb').read()
    same = a == b
    tag = 'IDENTICAL' if same else 'DIFFERENT'
    if c in INFO:
        tag = ('info: ' + tag)
    else:
        ok += same; bad += (not same)
    extra = ''
    if not same and len(a) == len(b):
        wa, wb = struct.unpack(f'<{len(a)//4}I', a), struct.unpack(f'<{len(b)//4}I', b)
        d = [i for i in range(len(wa)) if wa[i] != wb[i]]
        extra = f'  {len(d)}/{len(wa)} words differ, first at word {d[0]}: nv={wa[d[0]]:#x} amd={wb[d[0]]:#x}'
    print(f'{c:18s} {len(a):7d} bytes  {tag}{extra}')
print(f'\n{ok} identical, {bad} different (excluding info cases)')
sys.exit(1 if bad else 0)
