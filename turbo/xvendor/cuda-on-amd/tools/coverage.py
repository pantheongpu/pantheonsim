#!/usr/bin/env python3
"""coverage.py: dry-run a corpus of nvcc-generated PTX through the translator and rank blocking ops.

  coverage.py CORPUS_DIR [--ll-out DIR] [--md results/coverage.md] [--assembled results.tsv]

For every .entry kernel (and the .func it calls) every instruction is run through the emitter in
collect mode; an instruction the translator rejects is a "blocker" keyed by its full opcode
(`atom.global.add.f32`).  Kernel-level ranking: how many kernels contain the op, how many kernels
it blocks *alone* (fixing just that op would make them translatable).  --ll-out writes an LLVM
IR module with only the fully-translatable kernels per file, for the assemble check on the AMD box
(scripts/assemble_corpus.sh); its per-file verdicts (TSV: file<TAB>ok|fail<TAB>msg) can be fed back
with --assembled.
"""
import argparse, collections, glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module
from ptxtrans.ir import Module


def called(k):
    return {i.srcs[0].name for b in k.blocks for i in b.instrs if i.op == 'call'}


def family(key):
    return key.split('.')[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('corpus')
    ap.add_argument('--ll-out')
    ap.add_argument('--md', default='results/coverage.md')
    ap.add_argument('--assembled')
    ap.add_argument('--engine', default='r1', choices=['r1', 'm0'], help='m0 = the M0 emitter (baseline)')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.corpus, '*.ptx')))
    rows = []              # (file, kernel, ninstr, blockers frozenset)
    occ = collections.Counter()
    total_instr = 0
    parse_fail = []
    nfiles_with_kernels = 0
    if a.ll_out:
        os.makedirs(a.ll_out, exist_ok=True)
    for f in files:
        base = os.path.basename(f)[:-4]
        text = open(f).read()
        mod = parse(text, tolerant=True)
        for iss in mod.issues:
            parse_fail.append((base, iss))
        entries = [k for k in mod.kernels if not k.is_func]
        if not entries:
            continue
        nfiles_with_kernels += 1
        funcs = {k.name: k for k in mod.kernels if k.is_func}
        # per-function blockers: run each function/kernel through the emitter in collect mode
        from ptxtrans.emit_llvm import KernelEmitter
        from ptxtrans.passes import lower_guards
        blockers = {}
        for k in mod.kernels:
            c = []
            lower_guards(k)
            if a.engine == 'm0':
                sys.path.insert(0, os.path.dirname(__file__))
                import m0_emitter
                em = m0_emitter.KernelEmitter(mod, k, set())
                em.entry_hook = []
                for b in k.blocks:
                    for ins in b.instrs:
                        em.out = []
                        try:
                            em.instr(ins)
                        except Exception as e:
                            c.append((ins.op + ('.' + '.'.join(ins.mods) if ins.mods else ''), str(e), ins.text))
                if k.is_func:
                    c.append(('func.definition', 'device function', ''))
                for p in k.params:
                    if p.array is not None:
                        c.append(('param.byval-array', '', ''))
            else:
                KernelEmitter(mod, k, set(), funcs, c).emit()
            blockers[k.name] = c
        # inherit: a kernel calling a blocked function is blocked by that function's blockers
        def eff(k, seen=()):
            s = list(blockers[k.name])
            for cn in called(k):
                if cn in funcs and cn not in seen:
                    s += eff(funcs[cn], seen + (k.name,))
            return s
        good = []
        for k in entries:
            ni = sum(len(b.instrs) for b in k.blocks)
            bl = eff(k)
            keys = frozenset(x[0] for x in bl)
            total_instr += ni
            for x in bl:
                occ[x[0]] += 1
            rows.append((base, k.name, ni, keys, [x for x in bl][:3]))
            if not keys:
                good.append(k)
        if a.ll_out and good:
            need = set()
            for k in good:
                stack = list(called(k))
                while stack:
                    n = stack.pop()
                    if n in funcs and n not in need:
                        need.add(n)
                        stack += list(called(funcs[n]))
            m2 = Module(kernels=good + [funcs[n] for n in need], shared=mod.shared, globals=mod.globals, target=mod.target)
            try:
                open(os.path.join(a.ll_out, base + '.ll'), 'w').write(emit_module(m2))
            except Unsupported as e:
                print('emit failed for', base, e, file=sys.stderr)
    nk = len(rows)
    ok = [r for r in rows if not r[3]]
    kern_with = collections.Counter()
    sole = collections.Counter()
    for r in rows:
        for key in r[3]:
            kern_with[key] += 1
        if len(r[3]) == 1:
            sole[next(iter(r[3]))] += 1
    fam_k = collections.Counter()
    for r in rows:
        for fam in {family(k) for k in r[3]}:
            fam_k[fam] += 1
    asm = {}
    if a.assembled and os.path.exists(a.assembled):
        for line in open(a.assembled):
            p = line.rstrip('\n').split('\t')
            if len(p) >= 2:
                asm[p[0]] = p[1:]
    out = []
    out.append('# PTX coverage of PolyBench/GPU and Rodinia (dry run)\n')
    out.append(f'Corpus: {len(files)} `.ptx` files from `nvcc -O3 -arch=sm_86 -ptx` (CUDA 13.2), {nfiles_with_kernels} contain '
               f'`.entry` kernels, {nk} kernels, {total_instr} instructions.\n')
    out.append(f'**Translatable with no blocker: {len(ok)} of {nk} kernels ({100 * len(ok) // max(nk, 1)}%).**\n')
    if asm:
        okf = sum(1 for v in asm.values() if v[0] == 'ok')
        out.append(f'Assemble check (opt + llc gfx1030 on the AMD box): {okf} of {len(asm)} generated modules assemble.\n')
    out.append('\n## Blocking ops, ranked\n')
    out.append('| rank | op (full opcode) | kernels containing it | kernels blocked by it alone | occurrences |')
    out.append('|---|---|---|---|---|')
    keys = sorted(kern_with, key=lambda k: (-sole[k], -kern_with[k], k))
    for i, k in enumerate(sorted(kern_with, key=lambda k: (-kern_with[k], k)), 1):
        out.append(f'| {i} | `{k}` | {kern_with[k]} | {sole[k]} | {occ[k]} |')
    out.append('\n## Per op family\n')
    out.append('| family | kernels blocked |')
    out.append('|---|---|')
    for fam, n in fam_k.most_common():
        out.append(f'| `{fam}` | {n} |')
    out.append('\n## Per kernel\n')
    out.append('| file | kernel | instrs | status / blockers |')
    out.append('|---|---|---|---|')
    for base, kn, ni, keys_, _ in rows:
        st = 'ok' if not keys_ else ', '.join(f'`{x}`' for x in sorted(keys_))
        out.append(f'| {base} | {kn[:60]} | {ni} | {st} |')
    if parse_fail:
        out.append('\n## Parse-level failures (outside instructions)\n')
        for b, i in parse_fail[:60]:
            out.append(f'- {b}: {i}')
    if asm:
        bad = [(f, v) for f, v in asm.items() if v[0] != 'ok']
        if bad:
            out.append('\n## Generated modules that did not assemble\n')
            for f, v in bad:
                out.append(f'- {f}: {v[1][:200] if len(v) > 1 else ""}')
    os.makedirs(os.path.dirname(a.md) or '.', exist_ok=True)
    open(a.md, 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out[:6]))


if __name__ == '__main__':
    main()
