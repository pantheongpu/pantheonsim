#!/usr/bin/env python3
"""ptx2gcn: translate a PTX subset to LLVM IR for amdgcn (gfx1030 by default).

  ptx2gcn.py kernel.ptx -o kernel.ll [--dump-ir]

Pure text in, text out; the LLVM tools (opt/llc/ld.lld) are run by
scripts/build_co.sh on the AMD box.
"""
import argparse
import sys
from ptxtrans.ptx_parse import parse, Unsupported
from ptxtrans.emit_llvm import emit_module
from ptxtrans import warp


def select_kernels(mod, names):
    """keep the named entries plus every .func they (transitively) call"""
    import copy
    mod = copy.copy(mod)          # shallow: the caller's module keeps its kernel list
    byname = {k.name: k for k in mod.kernels}
    for n in names:
        if n in mod.failed:
            raise Unsupported(f'{n}: {mod.failed[n]}')
    missing = [n for n in names if n not in byname or byname[n].is_func]
    if missing:
        raise Unsupported(f'no such .entry: {missing}')
    keep, work = set(names), list(names)
    while work:
        k = byname[work.pop()]
        for b in k.blocks:
            for i in b.instrs:
                if i.op == 'call' and i.srcs[0].name in mod.failed:
                    raise Unsupported(f'{k.name} calls {i.srcs[0].name}: {mod.failed[i.srcs[0].name]}')
                if i.op == 'call' and i.srcs[0].name in byname and i.srcs[0].name not in keep:
                    keep.add(i.srcs[0].name)
                    work.append(i.srcs[0].name)
    mod.kernels = [k for k in mod.kernels if k.name in keep]
    return mod


def fail(msg):
    msg = ' '.join(str(msg).split())          # one line, however the reason was produced
    print(f'ptx2gcn: unsupported: {msg}', file=sys.stderr)
    return 2


def keep_going(text, cpu, report):
    """translate each .entry on its own to find out which ones work, then emit all that do as one module"""
    import copy
    mod = parse(text, only=[])                 # only=[]: a kernel that does not parse is recorded, not raised
    entries = [k.name for k in mod.kernels if not k.is_func]
    good = []
    for n in entries:
        try:
            emit_module(select_kernels(copy.deepcopy(mod), [n]), cpu)
            good.append(n)
            report.append({'name': n, 'ok': True, 'reason': ''})
        except Unsupported as e:
            report.append({'name': n, 'ok': False, 'reason': ' '.join(str(e).split())})
        except Exception as e:
            report.append({'name': n, 'ok': False, 'reason': f'internal error {type(e).__name__}: {e}'})
    for n in mod.failed_entries:
        report.append({'name': n, 'ok': False, 'reason': ' '.join(mod.failed[n].split())})
    if not good:
        raise Unsupported('no kernel of the module translates: ' + '; '.join(f"{r['name']}: {r['reason']}" for r in report)[:600])
    mod = select_kernels(mod, good)
    return mod, emit_module(mod, cpu)


def write_report(a, report):
    if a.report or a.keep_going:
        import json
        path = a.report or (a.out.rsplit('.', 1)[0] + '.json')
        json.dump({'wave_size': a.wave, 'kernels': report}, open(path, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ptx')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--cpu', default='gfx1030')
    ap.add_argument('--dump-ir', action='store_true')
    ap.add_argument('--kernel', action='append', default=[],
                    help='translate only this .entry (and the .func it calls); repeatable')
    ap.add_argument('--membermask', choices=['strict', 'check', 'trust'], default='strict',
                    help='warp-sync membermask policy (see ptxtrans/warp.py); default strict')
    ap.add_argument('--wave', type=int, choices=[32, 64], default=32,
                    help='AMD wave size to target: 32 = RDNA native; 64 = wave64 mapping (two PTX warps per wave; also '
                         'runs on RDNA in wave64 mode)')
    ap.add_argument('--fmad', choices=['on', 'off'], default='on',
                    help='contract plain mul+add/sub into FMA the way ptxas does by default (see emit_llvm.contract_prepare); off = never')
    ap.add_argument('--keep-going', action='store_true',
                    help='translate every .entry that can be translated into ONE module and report the others (see --report); '
                         'fails only when no entry translates')
    ap.add_argument('--report', metavar='FILE.json',
                    help='write {"wave_size", "kernels": [{"name", "ok", "reason"}]} (always written with --keep-going)')
    ap.add_argument('--mufu', choices=['exact', 'fast'], default='exact',
                    help='PTX .approx math (rcp/sqrt/rsqrt/ex2/lg2/sin/cos/tanh, div.approx/full): exact = bit-exact NVIDIA MUFU model (ptxtrans/mufu.py), '
                         'fast = the AMD hardware instructions (not bit-identical)')
    ap.add_argument('--nan', choices=['canonical', 'hardware'], default='canonical',
                    help='canonical: every NaN result of f32/f64 arithmetic is NVIDIA\'s 0x7fffffff/0x7fffffffffffffff (one select per op); hardware: AMD keeps a payload')
    ap.add_argument('--debug', action='store_true', help='let unexpected exceptions through with a traceback')
    a = ap.parse_args()
    warp.OPTS['membermask'] = a.membermask
    warp.OPTS['wave'] = a.wave
    warp.OPTS['fmad'] = a.fmad == 'on'
    warp.OPTS['mufu'] = a.mufu
    warp.OPTS['nan'] = a.nan
    # One error contract for every failure (parse, select, emit, internal): a single line
    #   ptx2gcn: unsupported: <reason>
    # on stderr and exit status 2, never a traceback.  --debug re-raises for development.
    report = []
    try:
        if a.keep_going:
            mod, text = keep_going(open(a.ptx).read(), a.cpu, report)
        else:
            mod = parse(open(a.ptx).read(), only=a.kernel or None)
            if a.kernel:
                mod = select_kernels(mod, a.kernel)
            text = emit_module(mod, a.cpu)
            report = [{'name': k.name, 'ok': True, 'reason': ''} for k in mod.kernels if not k.is_func]
    except Unsupported as e:
        write_report(a, report)
        return fail(str(e))
    except Exception as e:                  # parser/emitter bug or malformed PTX: still one line, same exit status
        if a.debug:
            raise
        write_report(a, report)
        return fail(f'internal error {type(e).__name__}: {e}')
    write_report(a, report)
    if a.wave == 64:    # function-level subtarget feature: how clang selects wave64 on gfx10+
        text = text.replace('attributes #0 = { nounwind', 'attributes #0 = { nounwind "target-features"="+wavefrontsize64,-wavefrontsize32"')
    open(a.out, 'w').write(text)
    if a.dump_ir:
        from ptxtrans.passes import lower_guards
        for k in mod.kernels:
            print(f'kernel {k.name}')
            for b in k.blocks:
                print(f' {b.label}:')
                for i in b.instrs:
                    print(f'    {i.op}.{".".join(i.mods)} {i.dst} <- {i.srcs}')
                print(f'    -> {b.term}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
