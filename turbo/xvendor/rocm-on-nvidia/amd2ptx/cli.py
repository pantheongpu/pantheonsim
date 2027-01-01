import sys, argparse
from .lift import lift_kernel, LiftError
from .elfco import CodeObject
from .emit_ptx import emit_ptx, EmitError
from .decode import DecodeError
from .passes import optimize

def lift_module(data, names=None, ptx_version="8.7", target="sm_86", keep_going=False, ir_out=None, opt=True, check_uniform=False, unroll=True):
    """Lift every kernel of a code object into one PTX module.  With keep_going a kernel that cannot be
    lifted becomes a '// AMD2PTX-UNSUPPORTED <name>: <reason>' line instead of failing the module."""
    co = CodeObject(data)
    names = names or co.kernel_names()
    ptx, bad = [], []
    for n in names:
        try:
            k = lift_kernel(data, n)
            if opt: optimize(k, unroll=unroll)
            if ir_out is not None: print(k.dump(), file=ir_out)
            s, _ = emit_ptx(k, ptx_version=ptx_version, target=target, check_uniform=check_uniform)
            ptx.append(s)
        except Exception as e:     # a lifter bug or an unsupported construct fails one kernel, not the module (with --keep-going)
            if not keep_going: raise
            bad.append(f"// AMD2PTX-UNSUPPORTED {n}: {type(e).__name__}: {str(e)[:200]}".replace('\n', ' '))
    head = f"// Lifted from AMDGCN {co.arch} by amd2ptx\n.version {ptx_version}\n.target {target}\n.address_size 64\n"
    # device globals (__device__ / __constant__): every data symbol of the code object, with its initial contents
    for gname, (gv, gsz, gsec) in sorted(co.data_symbols().items()):
        init = co.symbol_init(gname)
        if init is not None and any(init):
            head += f".global .align 16 .b8 {CodeObject.ptx_name(gname)}[{gsz}] = {{{','.join(str(b) for b in init)}}};\n"
        else: head += f".global .align 16 .b8 {CodeObject.ptx_name(gname)}[{gsz}];\n"
    body = "\n".join(s.split(".address_size 64\n", 1)[1] for s in ptx)
    return head + "\n".join(bad) + "\n" + body

def main(argv=None):
    ap = argparse.ArgumentParser(description="Lift AMDGCN (gfx1030) kernels to PTX")
    ap.add_argument("co"); ap.add_argument("-k", "--kernel", action="append")
    ap.add_argument("-o", "--out", default="-"); ap.add_argument("--ir", action="store_true", help="also print the IR to stderr")
    ap.add_argument("--ptx-version", default="8.7"); ap.add_argument("--target", default="sm_86")
    ap.add_argument("--keep-going", action="store_true"); ap.add_argument("--no-opt", action="store_true")
    ap.add_argument("--check-uniform", action="store_true", help="debug: trap on any non-warp-uniform branch condition")
    ap.add_argument("--no-unroll", action="store_true")
    a = ap.parse_args(argv)
    import os
    if os.environ.get('AMD2PTX_NOOPT'): a.no_opt = True
    if os.environ.get('AMD2PTX_CHECK_UNIFORM'): a.check_uniform = True
    if os.environ.get('AMD2PTX_NO_UNROLL'): a.no_unroll = True
    data = open(a.co, 'rb').read()
    out = lift_module(data, a.kernel, a.ptx_version, a.target, a.keep_going, sys.stderr if a.ir else None, not a.no_opt, a.check_uniform, not a.no_unroll)
    (sys.stdout if a.out == '-' else open(a.out, 'w')).write(out)

if __name__ == "__main__": main()
