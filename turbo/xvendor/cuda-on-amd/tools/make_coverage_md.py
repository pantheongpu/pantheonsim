#!/usr/bin/env python3
"""make_coverage_md.py SCRATCH_DIR  -- compose results/coverage.md from the four coverage.py reports
(cov_{n,f}_{m0,r1}.md; n = default flags, f = -use_fast_math)."""
import re, sys, os
S = sys.argv[1]


def section(path, head, n=None):
    t = open(path).read()
    a = t.index(head) + len(head)
    b = t.index('\n## ', a) if '\n## ' in t[a:] else len(t)
    body = t[a:b].strip('\n').split('\n')
    return '\n'.join(body if n is None else body[:n + 2])


def headline(path):
    t = open(path).read()
    m = re.search(r'\*\*Translatable with no blocker: (\d+) of (\d+) kernels \((\d+)%\)\.\*\*', t)
    c = re.search(r'Corpus: (\d+) `.ptx` files.*?(\d+) contain `.entry` kernels, (\d+) kernels, (\d+) instructions', t)
    a = re.search(r'Assemble check.*?: (\d+) of (\d+)', t)
    return m.groups(), c.groups(), (a.groups() if a else None)


out = ['# PTX coverage of PolyBench/GPU and Rodinia: which PTX ops block translation\n',
       'Dry run of the real benchmark kernels through the translator (no execution). Method:\n',
       '- Sources: PolyBench/GPU (21 `.cu`) and Rodinia (87 `.cu` in the CUDA dirs) compiled on the A10G box with nvcc 13.2, `-O3 -arch=sm_86 -ptx` '
       '(default flags), plus a second corpus built with `-use_fast_math` (so the `.ftz`, `.approx` and `div.full` forms fast-math builds emit are counted too). '
       'Each `.cu` is compiled on its own; files that are `#include`d fragments, use the removed `texture<>` reference API (kmeans, leukocyte, mummergpu, '
       'hybridsort, parts of bfs/heartwall) or need missing host headers are not in the corpus (listed at the end). A few host-only stubs (timers, a '
       '`cudaThreadSynchronize` define; `scripts/ptx_corpus/`) were needed to get PTX; no kernel code was changed. The PTX itself is not committed (third-party sources).',
       '- Each kernel and device function goes through the emitter in *collect* mode (`tools/coverage.py`): an instruction the translator rejects is a '
       '"blocker", keyed by its full opcode. "Blocked alone" = fixing only that opcode would make the kernel translatable.',
       '- Baseline = the M0 emitter (commit ec4c799, kept verbatim in `tools/m0_emitter.py`) driven by the new tolerant parser; "after r1" = this branch.',
       '- "Assembles" = the generated LLVM IR also passes `opt` + `llc -mcpu=gfx1030` on the AMD box (`scripts/assemble_corpus.sh`, which denies any `ds_*_b96`/`ds_*_dwordx3`). '
       'That checks the translation is well-formed AMDGCN, not that it is correct; correctness is what results/r1_tests.md measures on the card.\n',
       '## Headline\n',
       '| corpus | translator | .ptx files (with kernels) | kernels | instructions | kernels with no blocker | assemble on gfx1030 |',
       '|---|---|---|---|---|---|---|']
for label, key in (('default flags', 'n'), ('`-use_fast_math`', 'f')):
    for eng, en in (('M0 baseline', 'm0'), ('after r1', 'r1')):
        h, c, a = headline(f'{S}/cov_{key}_{en}.md')
        out.append(f'| {label} | {eng} | {c[0]} ({c[1]}) | {c[2]} | {c[3]} | {h[0]} of {h[1]} ({h[2]}%) | ' + (f'{a[0]} of {a[1]} modules' if a else 'n/a') + ' |')
out.append('\n(The assemble column covers one generated module per `.ptx` file that has at least one translatable kernel.)\n')
out.append('## Ranked blocking ops at baseline (M0), default flags\n')
out.append(section(f'{S}/cov_n_m0.md', '## Blocking ops, ranked\n', 30))
out.append('\n## Ranked blocking ops at baseline (M0), `-use_fast_math`\n')
out.append(section(f'{S}/cov_f_m0.md', '## Blocking ops, ranked\n', 30))
out.append('\n## Op families at baseline\n')
out.append('| family | kernels blocked (default) | kernels blocked (fast-math) |\n|---|---|---|')


def fam(path):
    d = {}
    for l in section(path, '## Per op family\n').split('\n')[2:]:
        m = re.match(r'\| `(.*)` \| (\d+) \|', l)
        if m:
            d[m.group(1)] = int(m.group(2))
    return d


fa, fb = fam(f'{S}/cov_n_m0.md'), fam(f'{S}/cov_f_m0.md')
for k in sorted(set(fa) | set(fb), key=lambda k: -(fa.get(k, 0) + fb.get(k, 0))):
    out.append(f'| `{k}` | {fa.get(k, 0)} | {fb.get(k, 0)} |')
out.append('\n## What remains blocked after r1\n')
out.append(section(f'{S}/cov_n_r1.md', '## Blocking ops, ranked\n'))
out.append('\nThe single remaining kernel is in `particlefilter` (float_seq): its double-precision `sin`/`cos` argument-reduction slow path is a `.func` that returns a '
           '16-byte aggregate through `.param .align 16 .b8 retval0[16]`. Every other kernel in both corpora translates and assembles.\n')
out.append('## Per-kernel tables\n')
out.append('`results/coverage_kernels_{m0,r1}_{normal,fastmath}.md` list every kernel with its blockers.\n')
out.append('## Files that produced no PTX\n')
out.append('Not compilable standalone with nvcc 13.2 (kernel sources `#include`d by a main file that is in the corpus instead, removed texture-reference API, or unavailable host libraries): '
           'leukocyte (matrix.h, texture), kmeans (texture), mummergpu (texture), hybridsort/mergesort/bucketsort (texture, GL), huffman main/hist (removed `deviceOverlap`), '
           'myocyte fragments, srad_v1 fragments (the `main` files that include them are in the corpus), bfs/kernel*.cu and heartwall/kernel.cu fragments.\n')
open('results/coverage.md', 'w').write('\n'.join(out) + '\n')
