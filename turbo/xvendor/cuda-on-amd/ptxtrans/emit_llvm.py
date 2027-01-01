"""ir.Module -> LLVM IR text for amdgcn-amd-amdhsa (AMDGPU backend).

Each non-SSA virtual register becomes an `alloca` (addrspace 5); `opt` mem2reg /
default<O2> rebuilds SSA.  Divergent control flow, EXEC masking, s_load of the
kernarg segment, s_waitcnt insertion and wave32 lowering are all done by the
AMDGPU backend: this emitter only has to state PTX semantics in LLVM terms.

`.func` device functions become `internal alwaysinline` LLVM functions.
"""
import re
from .ir import (Reg, Imm, Special, Sym, Addr, VecOp, TYPES)
from . import mufu
from .warp import WarpOps, WARP_SPECIALS, OPTS as WARP_OPTS
from .passes import lower_guards
from .ptx_parse import Unsupported

FLT_MIN_HEX = '0x3810000000000000'  # 2^-126 as a double literal (exact float)


_FLT = {'f32': 'float', 'f64': 'double', 'f16': 'half', 'bf16': 'bfloat', 'f16x2': '<2 x half>', 'bf16x2': '<2 x bfloat>'}
_FSFX = {'f32': 'f32', 'f64': 'f64', 'f16': 'f16', 'bf16': 'bf16', 'f16x2': 'v2f16', 'bf16x2': 'v2bf16'}


def fsfx(pty):
    return _FSFX.get(pty) or ('f32' if bits(pty) == 32 else 'f64')


def llty(pty):
    kind, bits = TYPES[pty]
    if kind == 'p':
        return 'i1'
    if kind == 'f':
        return _FLT[pty]
    return f'i{bits}'


def bits(pty):
    return TYPES[pty][1]


def isfloat(pty):
    return TYPES[pty][0] == 'f'


def issigned(pty):
    return pty.startswith('s')


def printf_layout(fmt):
    """[(offset, size, kind)], total bytes, count for a printf format under the vprintf ABI (int-sized args promoted, doubles, 8-byte pointers).
    A `*` width/precision is an extra int argument; %s is an 8-byte device pointer (kind 's': the call site copies the string, up to 63 bytes)."""
    import re as _re
    out, off = [], 0
    for m in _re.finditer(rb'%(?:%|[-+ #0]*(\d+|\*)?(?:\.(\d+|\*))?(hh|h|ll|l|z|j|t|L)?([diouxXcfFeEgGaAp]|s))', fmt):
        if m.group(0) == b'%%':
            continue
        conv, ln = m.group(4), m.group(3) or b''
        if m.group(2) == b'*':
            raise ValueError('a * precision is not supported (NVIDIA prints it literally)')
        for star in (m.group(1),):
            if star == b'*':
                off = (off + 3) & ~3
                out.append((off, 4, 'i'))
                off += 4
        if conv in b'fFeEgGaA':
            size, kind = 8, 'f'
        elif conv == b'p' or conv == b's' or ln in (b'l', b'll', b'z', b'j', b't'):
            size, kind = 8, 's' if conv == b's' else 'l'
        else:
            size, kind = 4, 'i'
        off = (off + size - 1) & ~(size - 1)
        out.append((off, size, kind))
        off += size
    return out, off, len(out)


def gname(n):
    return '@' + (n if re.fullmatch(r'[A-Za-z_][\w.]*', n) else '"' + n + '"')


_ORD = {'relaxed': 'monotonic', 'acquire': 'acquire', 'release': 'release', 'acq_rel': 'acq_rel'}
_SCOPE = {'cta': ' syncscope("workgroup")', 'gpu': ' syncscope("agent")', 'sys': '', 'cluster': ' syncscope("agent")'}
_ASP = {'global': ' addrspace(1)', 'shared': ' addrspace(3)', 'local': ' addrspace(5)', 'const': ' addrspace(4)',
        'generic': ''}
_ASN = {'global': 1, 'shared': 3, 'local': 5, 'const': 4}


class KernelEmitter(WarpOps):
    def __init__(self, mod, k, used_intr, funcs, collect=None):
        self.mod, self.k, self.intr, self.funcs = mod, k, used_intr, funcs
        self.collect = collect
        self.out = []
        self.n = 0
        self.shared = {s.name for s in mod.shared} | {s.name for s in k.shared}
        self.gsym = {g.name: g for g in mod.globals}
        self.lsym = {g.name: g for g in k.local}
        self.params = {p.name: p for p in k.params}
        self.pvars = dict(k.pvars)
        for r in k.rets:
            self.pvars[r.name] = r
        self.lab = {}
        self._contract, self._pend = set(), {}
        self.implicit = None
        self.entry_hook = []
        for b in k.blocks:
            base = re.sub(r'[^A-Za-z0-9_]', '_', b.label)
            nm, i = base, 0
            while nm in self.lab.values():
                i += 1
                nm = f'{base}_{i}'
            self.lab[b.label] = nm

    # ---- helpers -------------------------------------------------------
    def t(self):
        self.n += 1
        return f'%t{self.n}'

    def w(self, s):
        self.out.append('  ' + s)

    def bitcast(self, v, a, b):
        if a == b:
            return v
        t = self.t()
        self.w(f'{t} = bitcast {a} {v} to {b}')
        return t

    def reg_ty(self, r):
        return llty(self.k.regs[r.name])

    def slot(self, r):
        return 'r.' + re.sub(r'[^A-Za-z0-9_]', '_', r.name)

    def binop(self, name, lt, a, b):
        t = self.t()
        self.w(f'{t} = {name} {lt} {a}, {b}')
        return t

    def cast(self, name, a, v, b):
        t = self.t()
        self.w(f'{t} = {name} {a} {v} to {b}')
        return t

    def call(self, rt, name, args):
        t = self.t()
        a = ', '.join(f'{ty} {v}' for ty, v in args)
        self.w(f'{t} = call {rt} @{name}({a})')
        return t

    def decl(self, rt, name, argtys, attr='#1'):
        self.intr.add(f'declare {rt} @{name}({", ".join(argtys)}) {attr}')

    def icall(self, rt, name, args, attr='#1'):
        self.decl(rt, name, [a[0] for a in args], attr)
        return self.call(rt, name, args)

    def need(self, ins, ok_mods):
        bad = [m for m in ins.mods if m not in ok_mods and m not in TYPES]
        if bad:
            raise Unsupported(f'line {ins.line}: unsupported modifier(s) {bad} in `{ins.text}`')

    def special(self, name):
        if name in WARP_SPECIALS:
            return self.warp_special(name)
        kind, ax = name.split('.')
        if kind in ('tid', 'ctaid'):
            nm = 'workitem.id' if kind == 'tid' else 'workgroup.id'
            return self.icall('i32', f'llvm.amdgcn.{nm}.{ax}', [])
        # hidden kernel arguments (code object v5): block counts i32 @0/4/8, group sizes i16 @12/14/16
        if self.implicit is None:
            self.decl('ptr addrspace(4)', 'llvm.amdgcn.implicitarg.ptr', [])
            self.implicit = self.t()
            self.entry_hook.append(f'{self.implicit} = call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr()')
        i = 'xyz'.index(ax)
        p, t = self.t(), self.t()
        if kind == 'nctaid':
            self.w(f'{p} = getelementptr inbounds i8, ptr addrspace(4) {self.implicit}, i64 {4 * i}')
            self.w(f'{t} = load i32, ptr addrspace(4) {p}, align 4')
            return t
        self.w(f'{p} = getelementptr inbounds i8, ptr addrspace(4) {self.implicit}, i64 {12 + 2 * i}')
        t16 = self.t()
        self.w(f'{t16} = load i16, ptr addrspace(4) {p}, align 2')
        self.w(f'{t} = zext i16 {t16} to i32')
        return t

    @staticmethod
    def _sx(v, nbits):
        v &= (1 << nbits) - 1
        return v - (1 << nbits) if v >> (nbits - 1) else v

    def resize(self, v, frm, to, signed=False):
        """integer value v of LLVM int type frm -> to"""
        if frm == to:
            return v
        a, b = int(frm[1:]), int(to[1:])
        return self.cast('trunc' if b < a else ('sext' if signed else 'zext'), frm, v, to)

    @staticmethod
    def lsname(n):
        return re.sub(r'[^A-Za-z0-9_]', '_', n)

    def sym_addr(self, name):
        """address of a named symbol as (llvm int value, int type, space) or None"""
        if name in self.shared:
            return self.cast('ptrtoint', 'ptr addrspace(3)', gname(name), 'i32'), 'i32', 'shared'
        if name in self.lsym:
            return self.cast('ptrtoint', 'ptr addrspace(5)', f'%lcl.{self.lsname(name)}', 'i32'), 'i32', 'local'
        g = self.gsym.get(name)
        if g is not None:
            sp = 'const' if g.space == 'const' else 'global'
            return self.cast('ptrtoint', f'ptr addrspace({_ASN[sp]})', gname(name), 'i64'), 'i64', sp
        return None

    def get(self, op, pty, trunc=False):
        """Value of operand `op` as LLVM type llty(pty)."""
        lt = llty(pty)
        if isinstance(op, Reg):
            name, neg = op.name, False
            if name.startswith('!'):
                name, neg = name[1:], True
            if name not in self.k.regs:
                raise Unsupported(f'undeclared {name}')
            st = llty(self.k.regs[name])
            t = self.t()
            self.w(f'{t} = load {st}, ptr addrspace(5) %{self.slot(Reg(name))}')
            if neg:
                if st != 'i1':
                    raise Unsupported(f'negated non-predicate {name}')
                t = self.binop('xor', 'i1', t, 'true')
            if st != lt:
                sb = TYPES[self.k.regs[name]][1]
                if sb != bits(pty):
                    if trunc and not isfloat(pty) and sb > bits(pty) and st != 'i1' and lt != 'i1' \
                            and not isfloat(self.k.regs[name]):
                        return self.resize(t, st, lt)
                    raise Unsupported(f'register {name} ({self.k.regs[name]}) used as {pty}')
                if lt == 'i1' or st == 'i1':
                    raise Unsupported(f'register {name} ({self.k.regs[name]}) used as {pty}')
                return self.bitcast(t, st, lt)
            return t
        if isinstance(op, Imm):
            if lt == 'i1':
                return 'true' if op.value else 'false'
            if isfloat(pty):
                if not op.is_float_lit or op.bits != bits(pty):
                    raise Unsupported(f'literal {op} for {pty}')
                return self.bitcast(str(self._sx(op.value, bits(pty))), f'i{bits(pty)}', lt)
            if op.is_float_lit:
                raise Unsupported(f'float literal for {pty}')
            return str(self._sx(op.value, bits(pty)))
        if isinstance(op, Special):
            if lt == 'i64' and op.name in ('clock64', 'globaltimer'):
                return self.special64(op.name)
            if lt != 'i32':
                raise Unsupported(f'%{op.name} used as {pty}')
            return self.special(op.name)
        if isinstance(op, Sym):
            sa = self.sym_addr(op.name)
            if sa is not None and lt.startswith('i') and lt != 'i1':
                return self.resize(sa[0], sa[1], lt)
        raise Unsupported(f'operand {op}')

    def put(self, r, val, pty):
        st = self.reg_ty(r)
        lt = llty(pty)
        if st != lt:
            if TYPES[self.k.regs[r.name]][1] != bits(pty) or st == 'i1' or lt == 'i1':
                raise Unsupported(f'register {r.name} ({self.k.regs[r.name]}) written as {pty}')
            val = self.bitcast(val, lt, st)
        self.w(f'store {st} {val}, ptr addrspace(5) %{self.slot(r)}')

    def put_ext(self, r, val, pty):
        """store a possibly narrower integer value (ld.u8 into a b32 reg): extend by the type's signedness"""
        st = self.reg_ty(r)
        lt = llty(pty)
        if st != lt and not isfloat(pty) and lt != 'i1' and st != 'i1' and int(st[1:]) > int(lt[1:]) \
                and not isfloat(self.k.regs[r.name]):
            val = self.resize(val, lt, st, signed=issigned(pty))
            self.w(f'store {st} {val}, ptr addrspace(5) %{self.slot(r)}')
        else:
            self.put(r, val, pty)

    # ---- ftz / float helpers -------------------------------------------
    def flush(self, v):
        self.decl('float', 'llvm.fabs.f32', ['float'])
        a = self.icall('float', 'llvm.fabs.f32', [('float', v)])
        c = self.t()
        self.w(f'{c} = fcmp olt float {a}, {FLT_MIN_HEX}')
        z = self.icall('float', 'llvm.copysign.f32', [('float', '0.0'), ('float', v)])
        r = self.t()
        self.w(f'{r} = select i1 {c}, float {z}, float {v}')
        return r

    def fget(self, ins, op, ty):
        v = self.get(op, ty)
        if 'ftz' in ins.mods and ty == 'f32':
            v = self.flush(v)
        return v

    _HALF = ('f16', 'bf16', 'f16x2', 'bf16x2')

    def canon_half(self, v, ty):
        """NVIDIA's half-precision arithmetic returns the canonical NaN 0x7fff for every NaN result (AMD keeps a payload)"""
        lt = llty(ty)
        vec = ty.endswith('x2')
        it = '<2 x i16>' if vec else 'i16'
        c = self.t()
        self.w(f'{c} = fcmp uno {lt} {v}, {v}')
        iv = self.bitcast(v, lt, it)
        r = self.t()
        self.w(f'{r} = select {"<2 x i1>" if vec else "i1"} {c}, {it} {"<i16 32767, i16 32767>" if vec else "32767"}, {it} {iv}')
        return self.bitcast(r, it, lt)

    def canon_fp(self, v, ty):
        """NVIDIA's f32 arithmetic returns the canonical NaN 0x7fffffff for every NaN result; AMD keeps or invents a payload (0xffc00000 for
        sqrt of a negative). Done on the integer bits: LLVM folds the float-domain `select isnan(x), NaN, x` away because NaN payloads are
        'unspecified'. (f64 is left to the hardware: NVIDIA's f64 invalid results are 0xfff8000000000000 and propagated NaNs keep their payload, as on AMD.)"""
        i = self.bitcast(v, 'float', 'i32')
        ab = self.binop('and', 'i32', i, '2147483647')
        c = self.t()
        self.w(f'{c} = icmp ugt i32 {ab}, 2139095040')
        r = self.t()
        self.w(f'{r} = select i1 {c}, i32 2147483647, i32 {i}')
        return self.bitcast(r, 'i32', 'float')

    def sat01(self, v, ty):
        """.sat: clamp to [0, 1], NaN -> +0"""
        lt = llty(ty)
        vec = ty.endswith('x2')
        el = {'f16': 'half', 'bf16': 'bfloat', 'f16x2': 'half', 'bf16x2': 'bfloat', 'f32': 'float', 'f64': 'double'}[ty]
        one = f'<{el} 1.0, {el} 1.0>' if vec else '1.0'
        zero = 'zeroinitializer' if vec else '0.0'
        cv = '<2 x i1>' if vec else 'i1'
        gt, lo = self.t(), self.t()
        self.w(f'{gt} = fcmp ogt {lt} {v}, {zero}')
        self.w(f'{lo} = fcmp olt {lt} {v}, {one}')
        m = self.t()
        self.w(f'{m} = select {cv} {lo}, {lt} {v}, {lt} {one}')
        r = self.t()
        self.w(f'{r} = select {cv} {gt}, {lt} {m}, {lt} {zero}')
        return r

    def fput(self, ins, r, v, ty):
        if 'sat' in ins.mods and isfloat(ty) and ins.op in ('add', 'sub', 'mul', 'fma', 'mad'):
            v = self.sat01(v, ty)
        if ty in self._HALF and ins.op not in ('mov', 'copysign'):
            v = self.canon_half(v, ty)
        elif ty == 'f32' and WARP_OPTS.get('nan', 'canonical') == 'canonical' and ins.op not in ('mov', 'copysign', 'neg', 'abs'):
            v = self.canon_fp(v, ty)
        if 'ftz' in ins.mods and ty == 'f32':
            v = self.flush(v)
        self.put(r, v, ty)

    def rnd(self, ins):
        r = [m for m in ins.mods if m in ('rn', 'rz', 'rm', 'rp')]
        return r[0] if r else None

    # ---- instruction selection ----------------------------------------
    def instr(self, ins):
        fn = getattr(self, f'i_{ins.op}', None)
        if fn is None:
            raise Unsupported(f'line {ins.line}: PTX op `{ins.op}` not implemented: `{ins.text}`')
        fn(ins)

    def i__unparsed(self, ins):
        raise Unsupported(f'line {ins.line}: {ins.text}')

    def i_mov(self, ins):
        self.need(ins, set())
        ty = ins.ty
        if ins.dst is None:      # unpack: mov.b64 {lo,hi}, src
            d, s = ins.srcs[0], ins.srcs[1]
            if not isinstance(d, VecOp) or len(d.items) != 2 or bits(ty) not in (32, 64):
                raise Unsupported(f'line {ins.line}: mov unpack form `{ins.text}`')
            half = bits(ty) // 2
            wt = f'i{bits(ty)}'
            v = self.bitcast(self.get(s, ty), llty(ty), wt)
            lo = self.resize(v, wt, f'i{half}')
            hi = self.resize(self.binop('lshr', wt, v, str(half)), wt, f'i{half}')
            for r, x in zip(d.items, (lo, hi)):
                self.put(r, x, f'b{half}')
            return
        s = ins.srcs[0]
        if isinstance(s, VecOp):  # pack: mov.b64 d, {lo,hi}
            if len(s.items) != 2 or bits(ty) not in (32, 64):
                raise Unsupported(f'line {ins.line}: mov pack form `{ins.text}`')
            half = bits(ty) // 2
            wt = f'i{bits(ty)}'
            lo = self.resize(self.get(s.items[0], f'b{half}'), f'i{half}', wt)
            hi = self.resize(self.get(s.items[1], f'b{half}'), f'i{half}', wt)
            v = self.binop('or', wt, lo, self.binop('shl', wt, hi, str(half)))
            self.put(ins.dst, self.bitcast(v, wt, llty(ty)), ty)
            return
        self.put(ins.dst, self.get(s, ty), ty)

    # ---- memory ----------------------------------------------------------
    def _memq(self, ins):
        vol = 'volatile' in ins.mods
        order = next((_ORD[m] for m in ins.mods if m in _ORD), None)
        scope = next((_SCOPE[m] for m in ins.mods if m in _SCOPE), '')
        vec = next((int(m[1:]) for m in ins.mods if m in ('v2', 'v4')), 1)
        space = next((m for m in ins.mods if m in ('param', 'global', 'shared', 'local', 'const')), 'generic')
        return vol, order, scope, vec, space

    def i_ld(self, ins):
        self.need(ins, {'param', 'global', 'shared', 'local', 'const', 'nc', 'volatile', 'relaxed', 'acquire',
                        'weak', 'mmio', 'cta', 'gpu', 'sys', 'cluster', 'v2', 'v4', 'cg', 'ca', 'cs', 'lu',
                        'cv', 'L1', 'no_allocate', 'L2'})
        ty = ins.ty
        vol, order, scope, vec, space = self._memq(ins)
        a = ins.srcs[-1]
        if space == 'param':
            return self.ld_param(ins, a, ty, vec)
        ptr, asp = self.ptr(a, space)
        lt = llty(ty)
        ob = bits(ty) // 8
        if vec == 1:
            t = self.t()
            if order and not vol:
                self.w(f'{t} = load atomic {lt}, ptr{asp} {ptr}{scope} '
                       f'{order if order != "release" else "monotonic"}, align {ob}')
            else:
                self.w(f'{t} = load {"volatile " if vol else ""}{lt}, ptr{asp} {ptr}, align {ob}')
            self.put_ext(ins.dst, t, ty)
            return
        vt = f'<{vec} x {lt}>'
        t = self.t()
        self.w(f'{t} = load {"volatile " if vol else ""}{vt}, ptr{asp} {ptr}, align {vec * ob}')
        d = ins.srcs[0]
        if not isinstance(d, VecOp) or len(d.items) != vec:
            raise Unsupported(f'line {ins.line}: vector destination `{ins.text}`')
        for i, r in enumerate(d.items):
            e = self.t()
            self.w(f'{e} = extractelement {vt} {t}, i32 {i}')
            self.put_ext(r, e, ty)

    def i_ldu(self, ins):
        ins.mods = list(ins.mods) + ['global']
        self.i_ld(ins)

    def ld_param(self, ins, a, ty, vec):
        if vec != 1 or not (isinstance(a, Addr) and isinstance(a.base, Sym)):
            raise Unsupported(f'line {ins.line}: ld.param form `{ins.text}`')
        nm = a.base.name
        if nm in self.params:
            p = self.params[nm]
            if p.array is not None:
                if k_is_func := self.k.is_func:
                    raise Unsupported(f'line {ins.line}: byte-array parameter of a device function')
                g = self.t()
                self.w(f'{g} = getelementptr inbounds i8, ptr addrspace(4) %arg.{self.lsname(nm)}, i64 {a.offset}')
                t = self.t()
                self.w(f'{t} = load {llty(ty)}, ptr addrspace(4) {g}, align {min(max(bits(ty) // 8, 1), p.align)}')
                self.put_ext(ins.dst, t, ty)
                return
            if a.offset or bits(p.ty) != bits(ty):
                raise Unsupported(f'ld.param.{ty} of .{p.ty} param {nm}+{a.offset}')
            self.put_ext(ins.dst, self.bitcast(f'%arg.{self.lsname(nm)}', llty(p.ty), llty(ty)), ty)
            return
        if nm in self.pvars:
            p = self.ptr_pvar(nm, a.offset)
            t = self.t()
            self.w(f'{t} = load {llty(ty)}, ptr addrspace(5) {p}, align {max(bits(ty) // 8, 1)}')
            self.put_ext(ins.dst, t, ty)
            return
        raise Unsupported(f'line {ins.line}: ld.param of unknown {nm}')

    def ptr_pvar(self, nm, off):
        p = self.t()
        self.w(f'{p} = getelementptr inbounds i8, ptr addrspace(5) %pv.{self.lsname(nm)}, i32 {off}')
        return p

    def i_st(self, ins):
        self.need(ins, {'param', 'global', 'shared', 'local', 'volatile', 'relaxed', 'release', 'weak', 'mmio',
                        'cta', 'gpu', 'sys', 'cluster', 'v2', 'v4', 'cg', 'cs', 'wb', 'wt', 'L1', 'L2',
                        'no_allocate'})
        ty = ins.ty
        vol, order, scope, vec, space = self._memq(ins)
        a = ins.srcs[0]
        lt = llty(ty)
        ob = bits(ty) // 8
        if space == 'param':
            if vec != 1 or not (isinstance(a, Addr) and isinstance(a.base, Sym)) or a.base.name not in self.pvars:
                raise Unsupported(f'line {ins.line}: st.param form `{ins.text}`')
            p = self.ptr_pvar(a.base.name, a.offset)
            v = self.get(ins.srcs[1], ty, trunc=True)
            self.w(f'store {lt} {v}, ptr addrspace(5) {p}, align {max(ob, 1)}')
            return
        ptr, asp = self.ptr(a, space)
        if vec == 1:
            v = self.get(ins.srcs[1], ty, trunc=True)
            if order and not vol:
                self.w(f'store atomic {lt} {v}, ptr{asp} {ptr}{scope} '
                       f'{order if order != "acquire" else "monotonic"}, align {ob}')
            else:
                self.w(f'store {"volatile " if vol else ""}{lt} {v}, ptr{asp} {ptr}, align {ob}')
            return
        s = ins.srcs[1]
        if not isinstance(s, VecOp) or len(s.items) != vec:
            raise Unsupported(f'line {ins.line}: vector source `{ins.text}`')
        vt = f'<{vec} x {lt}>'
        cur = 'poison'
        for i, r in enumerate(s.items):
            e = self.get(r, ty, trunc=True)
            n = self.t()
            self.w(f'{n} = insertelement {vt} {cur}, {lt} {e}, i32 {i}')
            cur = n
        self.w(f'store {"volatile " if vol else ""}{vt} {cur}, ptr{asp} {ptr}, align {vec * ob}')

    def ptr(self, a, space):
        """pointer for an Addr in `space` -> (value, ' addrspace(n)' text)"""
        if not isinstance(a, Addr):
            raise Unsupported(f'address operand {a}')
        asp = _ASP[space]
        if isinstance(a.base, Sym):
            nm = a.base.name
            if space == 'shared' and nm in self.shared:
                base = gname(nm)
            elif space == 'local' and nm in self.lsym:
                base = f'%lcl.{self.lsname(nm)}'
            elif space in ('global', 'const') and nm in self.gsym:
                base = gname(nm)
            elif space == 'generic' and nm in self.gsym:
                sa = self.sym_addr(nm)
                v = sa[0]
                if a.offset:
                    v = self.binop('add', 'i64', v, str(a.offset))
                t = self.t()
                self.w(f'{t} = inttoptr i64 {v} to ptr')
                return t, asp
            else:
                raise Unsupported(f'symbol address {nm} in .{space}')
            p = self.t()
            self.w(f'{p} = getelementptr inbounds i8, ptr{asp} {base}, i64 {a.offset}')
            return p, asp
        r = a.base
        sb = TYPES[self.k.regs[r.name]][1]
        if space in ('shared', 'local'):
            ity = 'i32'
            base = self.resize(self.get(r, f'b{sb}'), f'i{sb}', 'i32')
        else:
            ity = 'i64'
            if sb != 64:
                raise Unsupported(f'{space} address in a {sb}-bit register {r.name}')
            base = self.get(r, 'b64')
        if a.offset:
            base = self.binop('add', ity, base, str(a.offset))
        t = self.t()
        self.w(f'{t} = inttoptr {ity} {base} to ptr{asp}')
        return t, asp

    def i_cvta(self, ins):
        self.need(ins, {'to', 'global', 'shared', 'local', 'const'})
        sp = next((m for m in ins.mods if m in _ASN), None)
        ty = ins.ty
        if sp is None or ty not in ('u64', 's64', 'b64', 'u32', 's32', 'b32'):
            raise Unsupported(f'line {ins.line}: cvta form `{ins.text}`')
        src = ins.srcs[0]
        if 'to' in ins.mods:  # generic -> space
            v = self.get(src, 'b64')
            p = self.t()
            self.w(f'{p} = inttoptr i64 {v} to ptr')
            q = self.t()
            self.w(f'{q} = addrspacecast ptr {p} to ptr addrspace({_ASN[sp]})')
            if sp in ('shared', 'local'):
                i = self.cast('ptrtoint', f'ptr addrspace({_ASN[sp]})', q, 'i32')
                self.put(ins.dst, self.resize(i, 'i32', llty(ty)), ty)
            else:
                self.put(ins.dst, self.cast('ptrtoint', f'ptr addrspace({_ASN[sp]})', q, 'i64'), ty)
        else:  # space -> generic
            if sp in ('shared', 'local'):
                v = self.resize(self.get(src, ty), llty(ty), 'i32')
                ity = 'i32'
            else:
                v = self.get(src, 'b64')
                ity = 'i64'
            p = self.t()
            self.w(f'{p} = inttoptr {ity} {v} to ptr addrspace({_ASN[sp]})')
            q = self.t()
            self.w(f'{q} = addrspacecast ptr addrspace({_ASN[sp]}) {p} to ptr')
            self.put(ins.dst, self.cast('ptrtoint', 'ptr', q, 'i64'), 'b64')

    # ---- atomics ---------------------------------------------------------
    def _atom_common(self, ins, has_dst):
        self.need(ins, {'global', 'shared', 'relaxed', 'acquire', 'release', 'acq_rel', 'cta', 'gpu', 'sys', 'cluster',
                        'add', 'min', 'max', 'and', 'or', 'xor', 'exch', 'cas', 'inc', 'dec', 'noftz', 'volatile',
                        'weak'})
        ty = ins.ty
        op = next((m for m in ins.mods if m in ('add', 'min', 'max', 'and', 'or', 'xor', 'exch', 'cas', 'inc', 'dec')),
                  None)
        space = next((m for m in ins.mods if m in ('global', 'shared')), 'generic')
        order = next((_ORD[m] for m in ins.mods if m in _ORD), 'monotonic')
        scope = next((_SCOPE[m] for m in ins.mods if m in _SCOPE), '')
        ptr, asp = self.ptr(ins.srcs[0], space)
        lt = llty(ty)
        al = bits(ty) // 8
        if op == 'cas':
            if isfloat(ty):
                raise Unsupported(f'line {ins.line}: float cas')
            cmp_, new = self.get(ins.srcs[1], ty), self.get(ins.srcs[2], ty)
            r = self.t()
            self.w(f'{r} = cmpxchg ptr{asp} {ptr}, {lt} {cmp_}, {lt} {new}{scope} '
                   f'{order if order != "release" else "acq_rel"} monotonic, align {al}')
            v = self.t()
            self.w(f'{v} = extractvalue {{ {lt}, i1 }} {r}, 0')
            if has_dst:
                self.put(ins.dst, v, ty)
            return
        val = self.get(ins.srcs[1], ty)
        if isfloat(ty):
            if op == 'add':
                name = 'fadd'
            elif op == 'exch':
                # exchange the bit pattern
                it = f'i{bits(ty)}'
                val = self.bitcast(val, lt, it)
                r = self.t()
                self.w(f'{r} = atomicrmw xchg ptr{asp} {ptr}, {it} {val}{scope} {order}, align {al}')
                if has_dst:
                    self.put(ins.dst, self.bitcast(r, it, lt), ty)
                return
            else:
                raise Unsupported(f'line {ins.line}: atom.{op}.{ty}')
        else:
            sg = issigned(ty)
            name = {'add': 'add', 'and': 'and', 'or': 'or', 'xor': 'xor', 'exch': 'xchg',
                    'min': 'min' if sg else 'umin', 'max': 'max' if sg else 'umax',
                    'inc': 'uinc_wrap', 'dec': 'udec_wrap'}[op]
            if op in ('inc', 'dec') and ty not in ('u32', 'u64', 'b32', 'b64'):
                raise Unsupported(f'line {ins.line}: atom.{op}.{ty}')
        r = self.t()
        self.w(f'{r} = atomicrmw {name} ptr{asp} {ptr}, {lt} {val}{scope} {order}, align {al}')
        if has_dst:
            self.put(ins.dst, r, ty)

    def i_atom(self, ins):
        self._atom_common(ins, True)

    def i_red(self, ins):
        self._atom_common(ins, False)

    def i_membar(self, ins):
        self.need(ins, {'gl', 'cta', 'sys'})
        sc = {'gl': ' syncscope("agent")', 'cta': ' syncscope("workgroup")', 'sys': ''}[ins.mods[0]]
        self.w(f'fence{sc} seq_cst')

    def i_fence(self, ins):
        self.need(ins, {'sc', 'acq_rel', 'cta', 'gpu', 'sys', 'cluster'})
        order = 'seq_cst' if 'sc' in ins.mods else 'acq_rel'
        sc = next((_SCOPE[m] for m in ins.mods if m in _SCOPE), '')
        self.w(f'fence{sc} {order}')

    def i_bar(self, ins):
        if 'warp' in ins.mods:
            return self.w_bar_warp(ins)
        self.need(ins, {'sync', 'aligned'})
        if 'sync' not in ins.mods or len(ins.srcs) != 1 or not isinstance(ins.srcs[0], Imm) \
                or ins.srcs[0].value != 0:
            raise Unsupported(f'line {ins.line}: only `bar.sync 0` is supported: `{ins.text}`')
        # same lowering clang uses for __syncthreads()
        self.decl('void', 'llvm.amdgcn.s.barrier', [], '#2')
        self.w('fence syncscope("workgroup") release')
        self.w('call void @llvm.amdgcn.s.barrier()')
        self.w('fence syncscope("workgroup") acquire')

    i_barrier = i_bar

    # ---- calls -----------------------------------------------------------
    # ---- device printf (vprintf) -----------------------------------------------------------------------------------
    # The call site appends a record to a module global ring (`xv_printf_buf`, 1 MiB, first word = bytes used) with an atomic add:
    #   u32 record size | u32 format length | u32 argument bytes | u32 threadIdx.x | format bytes + NUL (padded to 8) | argument bytes
    # The format string is a constant of the PTX (a `.global` byte array), so the translator copies it into the record and computes the
    # argument block size from it (vprintf ABI: each argument aligned to its own size). The shim drains the buffer after synchronisation
    # (cudaDeviceSynchronize, cudaStreamSynchronize, cudaDeviceReset, exit) and formats the records on the host with snprintf.
    # %s (a device string), `*` widths and records that do not fit (the ring is full) are not supported: the latter are dropped.
    PRINTF_CAP = 1 << 20

    def _trace_sym(self, reg, depth=0):
        """the Sym a register was (transitively, through mov/cvta) loaded from, or None"""
        defs = [i for b in self.k.blocks for i in b.instrs if i.dst is not None and getattr(i.dst, 'name', None) == reg]
        if len(defs) != 1 or depth > 6:
            return None
        d = defs[0]
        if d.op in ('mov', 'cvta') and d.srcs:
            o = d.srcs[0]
            if isinstance(o, Sym):
                return o.name
            if isinstance(o, Reg):
                return self._trace_sym(o.name, depth + 1)
        return None

    def _vprintf(self, ins, rets, args):
        if len(args) != 2 or len(rets) != 1:
            raise Unsupported(f'line {ins.line}: vprintf call form')
        # the .param names are reused by every call: the store that feeds THIS call is the last one before it in its block
        stored = []
        for b in self.k.blocks:
            if ins in b.instrs:
                for i in b.instrs[:b.instrs.index(ins)]:
                    if i.op == 'st' and 'param' in i.mods and isinstance(i.srcs[0], Addr) and isinstance(i.srcs[0].base, Sym) \
                            and i.srcs[0].base.name == args[0].name:
                        stored = [i]
        if len(stored) != 1 or not isinstance(stored[0].srcs[1], Reg):
            raise Unsupported(f'line {ins.line}: vprintf format argument is not a traceable constant string')
        sym = self._trace_sym(stored[0].srcs[1].name)
        g = self.gsym.get(sym) if sym else None
        if g is None or g.init is None:
            raise Unsupported(f'line {ins.line}: vprintf format is not a module-level constant string')
        fmt = bytes(g.init).split(b'\0')[0]
        try:
            lay, argsz, nargs = printf_layout(fmt)
        except ValueError as e:
            raise Unsupported(f'line {ins.line}: vprintf format {fmt!r}: {e}')
        self.intr.add('@@printf')
        fl = len(fmt)
        fpad = (fl + 1 + 7) & ~7
        spos = [o for o, _, k in lay if k == 's']
        recsz = 16 + fpad + ((argsz + 7) & ~7) + 64 * len(spos)
        av = 'null'
        if argsz:
            p1 = self.ptr_pvar(args[1].name, 0)
            av = self.t()
            self.w(f'{av} = load i64, ptr addrspace(5) {p1}, align 8')
        n = self.t()
        ok, no = f'%pf_ok{n[2:]}', f'%pf_end{n[2:]}'
        old = self.t()
        self.w(f'{old} = atomicrmw add ptr addrspace(1) @xv_printf_buf, i32 {recsz} syncscope("agent") monotonic, align 16')
        end = self.binop('add', 'i32', old, str(recsz))
        fit = self.t()
        self.w(f'{fit} = icmp ule i32 {end}, {self.PRINTF_CAP - 16}')
        self.w(f'br i1 {fit}, label {ok}, label {no}')
        self.w(f'{ok[1:]}:')
        base = self.t()
        old16 = self.binop('add', 'i32', old, '16')            # the first 16 bytes hold the used-bytes counter
        self.w(f'{base} = getelementptr inbounds i8, ptr addrspace(1) @xv_printf_buf, i32 {old16}')
        tid = self.icall('i32', 'llvm.amdgcn.workitem.id.x', [])

        def st32(off, v):
            q = self.t()
            self.w(f'{q} = getelementptr inbounds i8, ptr addrspace(1) {base}, i32 {16 + off}')
            self.w(f'store i32 {v}, ptr addrspace(1) {q}, align 4')
        st32(-16, recsz)
        st32(-12, fl)
        st32(-8, argsz)
        st32(-4, tid)
        data = fmt + b'\0'
        data += b'\0' * (fpad - len(data))
        for k in range(0, fpad, 4):
            st32(k, int.from_bytes(data[k:k + 4], 'little'))
        if argsz:
            dst = self.t()
            self.w(f'{dst} = getelementptr inbounds i8, ptr addrspace(1) {base}, i32 {16 + fpad}')
            src = self.t()
            self.w(f'{src} = inttoptr i64 {av} to ptr')
            self.intr.add('declare void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)')
            self.w(f'call void @llvm.memcpy.p1.p0.i64(ptr addrspace(1) {dst}, ptr {src}, i64 {argsz}, i1 false)')
            cur = ok[1:]
            for si, so in enumerate(spos):
                # %s: copy the string the pointer argument points to (up to 63 bytes, NUL padded) into a 64-byte slot after the arguments
                pp = self.t()
                self.w(f'{pp} = getelementptr inbounds i8, ptr {src}, i64 {so}')
                sp = self.t()
                self.w(f'{sp} = load i64, ptr {pp}, align 1')
                sptr = self.t()
                self.w(f'{sptr} = inttoptr i64 {sp} to ptr')
                slot = self.t()
                self.w(f'{slot} = getelementptr inbounds i8, ptr addrspace(1) {base}, i32 {16 + fpad + ((argsz + 7) & ~7) + 64 * si}')
                lp, bd, nx = f'pf_l{n[2:]}_{si}', f'pf_b{n[2:]}_{si}', f'pf_n{n[2:]}_{si}'
                self.w(f'br label %{lp}')
                self.w(f'{lp}:')
                j = self.t()
                done = self.t()
                nj = self.t()
                self.w(f'{j} = phi i32 [ 0, %{cur} ], [ {nj}, %{bd} ]')
                self.w(f'{done} = icmp uge i32 {j}, 63')
                self.w(f'br i1 {done}, label %{nx}, label %{bd}')
                self.w(f'{bd}:')
                cp = self.t()
                self.w(f'{cp} = getelementptr inbounds i8, ptr {sptr}, i32 {j}')
                ch = self.t()
                self.w(f'{ch} = load i8, ptr {cp}, align 1')
                dp = self.t()
                self.w(f'{dp} = getelementptr inbounds i8, ptr addrspace(1) {slot}, i32 {j}')
                self.w(f'store i8 {ch}, ptr addrspace(1) {dp}, align 1')
                self.w(f'{nj} = add i32 {j}, 1')
                z = self.t()
                self.w(f'{z} = icmp eq i8 {ch}, 0')
                self.w(f'br i1 {z}, label %{nx}, label %{lp}')
                self.w(f'{nx}:')
                cur = nx
            ok_label_last = cur
        self.w(f'br label {no}')
        self.w(f'{no[1:]}:')
        rp = self.ptr_pvar(rets[0].name, 0)
        self.w(f'store i32 {nargs}, ptr addrspace(5) {rp}, align 4')

    def i_call(self, ins):
        self.need(ins, {'uni'})
        callee, rets, args = ins.srcs[0].name, ins.srcs[1].items, ins.srcs[2].items
        f = self.funcs.get(callee)
        if f is None and callee == 'vprintf':
            return self._vprintf(ins, rets, args)
        if f is None:
            raise Unsupported(f'line {ins.line}: call to undefined function {callee}')
        if len(args) != len(f.params) or len(rets) != len(f.rets):
            raise Unsupported(f'line {ins.line}: call arity mismatch for {callee}')
        argv = []
        for a, p in zip(args, f.params):
            if p.array is not None or a.name not in self.pvars:
                raise Unsupported(f'line {ins.line}: call argument {a.name} ({p.name}) not a scalar .param var')
            ptr = self.ptr_pvar(a.name, 0)
            t = self.t()
            self.w(f'{t} = load {llty(p.ty)}, ptr addrspace(5) {ptr}, align {max(bits(p.ty) // 8, 1)}')
            argv.append(f'{llty(p.ty)} {t}')
        if len(f.rets) > 1 or (f.rets and f.rets[0].array is not None):
            raise Unsupported(f'line {ins.line}: call returning aggregate')
        if f.rets:
            rt = llty(f.rets[0].ty)
            t = self.t()
            self.w(f'{t} = call {rt} {gname(callee)}({", ".join(argv)})')
            ptr = self.ptr_pvar(rets[0].name, 0)
            self.w(f'store {rt} {t}, ptr addrspace(5) {ptr}, align {max(bits(f.rets[0].ty) // 8, 1)}')
        else:
            self.w(f'call void {gname(callee)}({", ".join(argv)})')

    # ---- ALU ---------------------------------------------------------------
    # ---- FMA contraction (ptxas --fmad=true, its default) ------------------------------------------------------------
    # PTX `mul.f32`/`add.f32`/`sub.f32` (and .f64) WITHOUT an explicit rounding modifier may be contracted by ptxas into an
    # FMA; `.rn` forms never are. Measured on an A10G with CUDA 13.2 (cuda_tests/contract_probe.cu, results/contract_probe_a10g.txt):
    # a plain mul whose result is read only by plain add/sub is fused (either operand position, sub too, f64 too, also when two
    # adds read it); a plain mul that is also read by anything else (a store, a mov) is not; explicit .rn on either side is not;
    # for a*b + c*d the first product is fused. The emitter does exactly that and no more: a plain mul qualifies when its
    # register has a single definition and every read of it is a plain add/sub of the SAME basic block after it; such a mul is
    # not emitted (its operands are remembered) and each consuming add/sub becomes llvm.fma(a, b, +-c) (explicit, so LLVM's
    # CSE/flag merging cannot change it). .ftz mul+add pairs (both .ftz) contract too (inputs flushed, result flushed: fma.rn.ftz).
    # Not done: contraction across basic blocks (ptxas does it).
    @staticmethod
    def _regnames(op):
        if isinstance(op, Reg):
            return [op.name]
        if isinstance(op, VecOp):
            return [n for it in op.items for n in KernelEmitter._regnames(it)]
        if isinstance(op, Addr):
            return KernelEmitter._regnames(op.base)
        return []

    def _plain_fadd(self, ins):
        return (ins.op in ('add', 'sub') and isfloat(ins.ty) and ins.ty in ('f32', 'f64', 'f16') and not self.rnd(ins)
                and 'sat' not in ins.mods and 'cc' not in ins.mods)

    def contract_prepare(self):
        self._contract, self._pend = set(), {}
        if not WARP_OPTS.get('fmad', True):
            return
        defs, uses = {}, {}
        for bi, b in enumerate(self.k.blocks):
            for ii, ins in enumerate(b.instrs):
                for d in (ins.dst, getattr(ins, 'dst2', None)):
                    if isinstance(d, Reg):
                        defs.setdefault(d.name, []).append(ins)
                for s_ in ins.srcs:
                    for n in self._regnames(s_):
                        uses.setdefault(n, []).append((bi, ii, ins))
                if ins.guard is not None:
                    uses.setdefault(ins.guard[0].name, []).append((bi, ii, ins))
        for bi, b in enumerate(self.k.blocks):
            for ii, ins in enumerate(b.instrs):
                if (ins.op == 'mul' and isfloat(ins.ty) and ins.ty in ('f32', 'f64', 'f16') and not self.rnd(ins) and 'sat' not in ins.mods
                        and ins.guard is None and isinstance(ins.dst, Reg) and len(defs.get(ins.dst.name, [])) == 1):
                    us = uses.get(ins.dst.name, [])
                    if us and all(ub == bi and ui > ii and self._plain_fadd(u) and u.guard is None and u.ty == ins.ty and ('ftz' in u.mods) == ('ftz' in ins.mods)
                                  and all(isinstance(x, Reg) for x in u.srcs[:2]) for ub, ui, u in us):
                        self._contract.add(id(ins))

    def _contract_mul(self, ins):
        """a qualifying plain mul: remember the operands, emit nothing (the consuming add/sub emits the fma)"""
        ty = ins.ty
        a, b = (self.fget(ins, s_, ty) for s_ in ins.srcs[:2])
        self._pend[ins.dst.name] = (a, b)

    def _materialize(self, reg, ty):
        a, b = self._pend[reg.name]
        return self.binop('fmul', llty(ty), a, b)

    def _contract_addsub(self, ins, fname):
        """plain add/sub reading a pending product -> fma; returns False when it reads none"""
        x, y = ins.srcs[:2]
        px, py = x.name in self._pend, y.name in self._pend
        if not (px or py):
            return False
        ty = ins.ty
        lt = llty(ty)
        sfx = fsfx(ty)
        if px:      # the first operand's product is the one ptxas fuses (a*b + c*d)
            a, b = self._pend[x.name]
            c = self._materialize(y, ty) if py else self.fget(ins, y, ty)
            if fname == 'fsub':
                nc = self.t()
                self.w(f'{nc} = fneg {lt} {c}')
                c = nc
        else:
            a, b = self._pend[y.name]
            c = self.fget(ins, x, ty)
            if fname == 'fsub':        # x - a*b = fma(-a, b, x)
                na = self.t()
                self.w(f'{na} = fneg {lt} {a}')
                a = na
        r = self.icall(lt, f'llvm.fma.{sfx}', [(lt, a), (lt, b), (lt, c)])
        self.fput(ins, ins.dst, r, ty)
        return True

    def _arith(self, ins, iname, fname=None, allow=()):
        self.need(ins, set(allow) | {'rn', 'ftz', 'sat'})
        ty = ins.ty
        if isfloat(ty):
            if fname is None:
                raise Unsupported(f'{ins.op}.{ty}')
            if ty in ('bf16', 'bf16x2') and fname in ('fadd', 'fsub', 'fmul') and not self.rnd(ins) or ty in ('bf16', 'bf16x2') and self.rnd(ins) == 'rn':
                a, b = (self.fget(ins, s_, ty) for s_ in ins.srcs[:2])
                one = '1.0' if ty == 'bf16' else '<bfloat 1.0, bfloat 1.0>'
                nzero = '-0.0' if ty == 'bf16' else '<bfloat -0.0, bfloat -0.0>'
                if fname == 'fmul':
                    r = self._bf16_fma(a, b, nzero, ty)
                else:
                    if fname == 'fsub':
                        nb = self.t()
                        self.w(f'{nb} = fneg {llty(ty)} {b}')
                        b = nb
                    r = self._bf16_fma(a, one, b, ty) if False else self._bf16_fma(a, one, b, ty)
                self.fput(ins, ins.dst, r, ty)
                return
            if fname == 'fmul' and id(ins) in self._contract:
                return self._contract_mul(ins)
            if fname in ('fadd', 'fsub') and self._pend and self._plain_fadd(ins) and self._contract_addsub(ins, fname):
                return
            a, b = (self.fget(ins, s, ty) for s in ins.srcs[:2])
            r = self.binop(fname, llty(ty), a, b)
            self.fput(ins, ins.dst, r, ty)
        else:
            a, b = (self.get(s, ty) for s in ins.srcs[:2])
            self.put(ins.dst, self.binop(iname, llty(ty), a, b), ty)

    def _dir(self, ins, kind):
        """add/sub/mul with a directed rounding mode via error-free transforms."""
        ty, rm = ins.ty, self.rnd(ins)
        lt = llty(ty)
        a, b = (self.fget(ins, s, ty) for s in ins.srcs[:2])
        sfx = fsfx(ty)
        fin = self.binop('and', 'i1', self.isfinite(a, lt), self.isfinite(b, lt))
        if kind == 'mul' and bits(ty) == 32:
            # the product of two f32 is exact in f64 (also for denormals): one correct rounding, exact residual
            da, db = self.cast('fpext', 'float', a, 'double'), self.cast('fpext', 'float', b, 'double')
            p = self.binop('fmul', 'double', da, db)
            r = self.cast('fptrunc', 'double', p, 'float')
            e64 = self.binop('fsub', 'double', p, self.cast('fpext', 'float', r, 'double'))
            e = self.cast('fptrunc', 'double', e64, 'float')   # underflow of e to 0 loses the sign: use ordered compare below
            gt = self.t()
            self.w(f'{gt} = fcmp ogt double {e64}, 0.0')
            lt_ = self.t()
            self.w(f'{lt_} = fcmp olt double {e64}, 0.0')
            ng = self.t()
            self.w(f'{ng} = select i1 {lt_}, float -1.0, float 0.0')
            e = self.t()
            self.w(f'{e} = select i1 {gt}, float 1.0, float {ng}')
        elif kind == 'mul':
            r = self.binop('fmul', lt, a, b)
            na = self.t()
            self.w(f'{na} = fneg {lt} {r}')
            e = self.icall(lt, f'llvm.fma.{sfx}', [(lt, a), (lt, b), (lt, na)])
        else:
            if kind == 'sub':
                nb = self.t()
                self.w(f'{nb} = fneg {lt} {b}')
                b = nb
            r = self.binop('fadd', lt, a, b)
            bb = self.binop('fsub', lt, r, a)          # Knuth TwoSum error term
            ea = self.binop('fsub', lt, r, bb)
            e1 = self.binop('fsub', lt, a, ea)
            e2 = self.binop('fsub', lt, b, bb)
            e = self.binop('fadd', lt, e1, e2)
        res = self.dir_adjust(r, e, ty, rm, fin)
        if rm == 'rm' and kind in ('add', 'sub'):
            # exact zero from operands that are not both +0 is -0 when rounding toward -inf
            res = self.zero_fix(res, e, a, b, lt)
        self.fput(ins, ins.dst, res, ty)

    def zero_fix(self, res, e, a, b, lt, ea_zero=None):
        n = 32 if lt == 'float' else 64
        it = f'i{n}'
        rb = self.bitcast(res, lt, it)
        pz = self.t()
        self.w(f'{pz} = icmp eq {it} {rb}, 0')
        ez = self.t()
        self.w(f'{ez} = fcmp oeq {lt} {e}, 0.0')
        ab = self.bitcast(a, lt, it)
        bb_ = self.bitcast(b, lt, it)
        both = self.binop('and', 'i1', self._icmp0(ab, it), self._icmp0(bb_, it))
        nboth = self.binop('xor', 'i1', both, 'true')
        cond = self.binop('and', 'i1', self.binop('and', 'i1', pz, ez), nboth)
        signbit = '-2147483648' if n == 32 else '-9223372036854775808'
        o = self.t()
        self.w(f'{o} = select i1 {cond}, {it} {signbit}, {it} {rb}')
        return self.bitcast(o, it, lt)

    def _fma_zero_fix(self, res, u, p, fc):
        rb = self.bitcast(res, 'float', 'i32')
        pz = self._icmp0(rb, 'i32')
        uz = self.t()
        self.w(f'{uz} = fcmp oeq double {u}, 0.0')
        pb = self.bitcast(p, 'double', 'i64')
        cb = self.bitcast(fc, 'double', 'i64')
        both = self.binop('and', 'i1', self._icmp0(pb, 'i64'), self._icmp0(cb, 'i64'))
        nboth = self.binop('xor', 'i1', both, 'true')
        cond = self.binop('and', 'i1', self.binop('and', 'i1', pz, uz), nboth)
        o = self.t()
        self.w(f'{o} = select i1 {cond}, i32 -2147483648, i32 {rb}')
        return self.bitcast(o, 'i32', 'float')

    def _icmp0(self, v, it):
        t = self.t()
        self.w(f'{t} = icmp eq {it} {v}, 0')
        return t

    def isfinite(self, v, lt):
        sfx = 'f32' if lt == 'float' else 'f64'
        a = self.icall(lt, f'llvm.fabs.{sfx}', [(lt, v)])
        c = self.t()
        self.w(f'{c} = fcmp olt {lt} {a}, {"0x7FF0000000000000"}')
        return c

    def dir_adjust(self, r, e, ty, rm, finite_in=None):
        """r = RN result, e = exact error term (exact - r, only its sign matters); move r by one ulp toward `rm`.
        finite_in: i1 'all inputs finite'; an infinite RN result then is an overflow, which directed modes may
        turn into +-max finite instead of +-inf."""
        lt, n = llty(ty), bits(ty)
        it = f'i{n}'
        zero = '0.0'
        enz = self.t()
        self.w(f'{enz} = fcmp one {lt} {e}, {zero}')
        epos = self.t()
        self.w(f'{epos} = fcmp ogt {lt} {e}, {zero}')
        eneg = self.t()
        self.w(f'{eneg} = fcmp olt {lt} {e}, {zero}')
        rbits = self.bitcast(r, lt, it)
        mask = '2139095040' if n == 32 else '9218868437227405312'
        ex = self.binop('and', it, rbits, mask)
        fin = self.t()
        self.w(f'{fin} = icmp ne {it} {ex}, {mask}')
        rpos = self.t()
        self.w(f'{rpos} = fcmp ogt {lt} {r}, {zero}')
        rneg = self.t()
        self.w(f'{rneg} = fcmp olt {lt} {r}, {zero}')
        rzero = self.t()
        self.w(f'{rzero} = fcmp oeq {lt} {r}, {zero}')
        signbit = '-2147483648' if n == 32 else '-9223372036854775808'
        plus = self.binop('add', it, rbits, '1')
        minus = self.binop('sub', it, rbits, '1')
        up = self.t()      # next value toward +inf
        self.w(f'{up} = select i1 {rpos}, {it} {plus}, {it} {minus}')
        up2 = self.t()
        self.w(f'{up2} = select i1 {rzero}, {it} 1, {it} {up}')
        dn = self.t()      # next value toward -inf
        self.w(f'{dn} = select i1 {rpos}, {it} {minus}, {it} {plus}')
        negmin = self.binop('or', it, signbit, '1')
        dn2 = self.t()
        self.w(f'{dn2} = select i1 {rzero}, {it} {negmin}, {it} {dn}')
        if rm == 'rp':
            go_up, go_dn = self.binop('and', 'i1', enz, epos), 'false'
        elif rm == 'rm':
            go_up, go_dn = 'false', self.binop('and', 'i1', enz, eneg)
        else:  # rz: exact>0 -> round down; exact<0 -> round up
            go_dn = self.binop('and', 'i1', self.binop('and', 'i1', enz, eneg), rpos)
            go_up = self.binop('and', 'i1', self.binop('and', 'i1', enz, epos), rneg)
        if go_up != 'false':
            go_up = self.binop('and', 'i1', go_up, fin)
        if go_dn != 'false':
            go_dn = self.binop('and', 'i1', go_dn, fin)
        o1 = self.t()
        self.w(f'{o1} = select i1 {go_up}, {it} {up2}, {it} {rbits}')
        o2 = self.t()
        self.w(f'{o2} = select i1 {go_dn}, {it} {dn2}, {it} {o1}')
        if finite_in is not None:
            maxb = '2139095039' if n == 32 else '9218868437227405311'   # +max finite bits
            nmaxb = '-8388609' if n == 32 else '-4503599627370497'      # -max finite bits
            inf = self.t()
            self.w(f'{inf} = icmp eq {it} {ex}, {mask}')   # exponent all ones, finite inputs => overflow to +-inf
            ovf = self.binop('and', 'i1', inf, finite_in)
            if rm == 'rz':
                pos_max, neg_max = 'true', 'true'
            elif rm == 'rm':      # toward -inf: +overflow -> +max, -overflow stays -inf
                pos_max, neg_max = 'true', 'false'
            else:                 # rp: +overflow stays +inf, -overflow -> -max
                pos_max, neg_max = 'false', 'true'
            r1 = o2
            if pos_max == 'true':
                c1 = self.binop('and', 'i1', ovf, rpos)
                r1 = self.t()
                self.w(f'{r1} = select i1 {c1}, {it} {maxb}, {it} {o2}')
            if neg_max == 'true':
                c2 = self.binop('and', 'i1', ovf, rneg)
                r2 = self.t()
                self.w(f'{r2} = select i1 {c2}, {it} {nmaxb}, {it} {r1}')
                r1 = r2
            o2 = r1
        return self.bitcast(o2, it, lt)

    # carry chain (add.cc / addc / sub.cc / subc / mad.cc / madc): PTX CC.CF lives in one hidden i1 register
    def _cc_in(self):
        t = self.t()
        self.w(f'{t} = load i1, ptr addrspace(5) %r.__cc')
        return t

    def _cc_out(self, x, wt, n):
        c = self.binop('lshr', wt, x, str(n))
        self.w(f'store i1 {self.cast("trunc", wt, c, "i1")}, ptr addrspace(5) %r.__cc')

    def _carry(self, ins, kind, with_in, with_out):
        self.need(ins, {'cc', 'lo', 'hi'})
        ty = ins.ty
        if isfloat(ty) or bits(ty) not in (32, 64):
            raise Unsupported(f'line {ins.line}: carry op on .{ty}')
        n, lt = bits(ty), llty(ty)
        wt = f'i{n + 1}'
        ext = 'sext' if issigned(ty) and kind == 'madprod' else 'zext'
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        cin = self.cast('zext', 'i1', self._cc_in(), wt) if with_in else '0'
        if kind == 'madprod':
            c = self.get(ins.srcs[2], ty)
            w2 = f'i{2 * n}'
            m = self.binop('mul', w2, self.cast(ext, lt, a, w2), self.cast(ext, lt, b, w2))
            if 'hi' in ins.mods:
                m = self.binop('lshr', w2, m, str(n))
            part = self.cast('trunc', w2, m, lt)
            x = self.binop('add', wt, self.cast('zext', lt, part, wt), self.cast('zext', lt, c, wt))
            x = self.binop('add', wt, x, cin)
        elif kind == 'add':
            x = self.binop('add', wt, self.cast('zext', lt, a, wt), self.cast('zext', lt, b, wt))
            x = self.binop('add', wt, x, cin)
        else:  # sub: borrow
            x = self.binop('sub', wt, self.cast('zext', lt, a, wt), self.cast('zext', lt, b, wt))
            x = self.binop('sub', wt, x, cin)
        self.put(ins.dst, self.cast('trunc', wt, x, lt), ty)
        if with_out:
            self._cc_out(x, wt, n)

    def i_add(self, ins):
        if 'cc' in ins.mods:
            return self._carry(ins, 'add', False, True)
        if isfloat(ins.ty) and self.rnd(ins) in ('rz', 'rm', 'rp'):
            return self._dir(ins, 'add')
        self._arith(ins, 'add', 'fadd')

    def i_addc(self, ins):
        self._carry(ins, 'add', True, 'cc' in ins.mods)

    def i_sub(self, ins):
        if 'cc' in ins.mods:
            return self._carry(ins, 'sub', False, True)
        if isfloat(ins.ty) and self.rnd(ins) in ('rz', 'rm', 'rp'):
            return self._dir(ins, 'sub')
        self._arith(ins, 'sub', 'fsub')

    def i_subc(self, ins):
        self._carry(ins, 'sub', True, 'cc' in ins.mods)

    def i_madc(self, ins):
        self._carry(ins, 'madprod', True, 'cc' in ins.mods)

    def i_and(self, ins):
        self._arith(ins, 'and')

    def i_or(self, ins):
        self._arith(ins, 'or')

    def i_xor(self, ins):
        self._arith(ins, 'xor')

    def i_not(self, ins):
        ty = ins.ty
        a = self.get(ins.srcs[0], ty)
        self.put(ins.dst, self.binop('xor', llty(ty), a, 'true' if ty == 'pred' else '-1'), ty)

    def i_neg(self, ins):
        self.need(ins, {'ftz'})
        ty = ins.ty
        if isfloat(ty):
            a = self.fget(ins, ins.srcs[0], ty)
            t = self.t()
            self.w(f'{t} = fneg {llty(ty)} {a}')
            self.fput(ins, ins.dst, t, ty)
        else:
            a = self.get(ins.srcs[0], ty)
            self.put(ins.dst, self.binop('sub', llty(ty), '0', a), ty)

    def i_abs(self, ins):
        self.need(ins, {'ftz'})
        ty = ins.ty
        lt = llty(ty)
        if isfloat(ty):
            a = self.fget(ins, ins.srcs[0], ty)
            sfx = fsfx(ty)
            r = self.icall(lt, f'llvm.fabs.{sfx}', [(lt, a)])
            self.fput(ins, ins.dst, r, ty)
        else:
            a = self.get(ins.srcs[0], ty)
            r = self.icall(lt, f'llvm.abs.{lt}', [(lt, a), ('i1', 'false')])
            self.put(ins.dst, r, ty)

    def i_copysign(self, ins):
        ty, lt = ins.ty, llty(ins.ty)
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        sfx = fsfx(ty)
        # PTX: sign of a, magnitude of b
        self.put(ins.dst, self.icall(lt, f'llvm.copysign.{sfx}', [(lt, b), (lt, a)]), ty)

    def i_mul(self, ins):
        self.need(ins, {'lo', 'hi', 'wide', 'rn', 'ftz', 'rz', 'rm', 'rp', 'sat'})
        ty = ins.ty
        if isfloat(ty):
            if self.rnd(ins) in ('rz', 'rm', 'rp'):
                return self._dir(ins, 'mul')
            self._arith(ins, None, 'fmul')
            return
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        lt, n = llty(ty), bits(ty)
        ext = 'sext' if issigned(ty) else 'zext'
        if 'wide' in ins.mods:
            wt = f'i{2 * n}'
            r = self.binop('mul', wt, self.cast(ext, lt, a, wt), self.cast(ext, lt, b, wt))
            self.put(ins.dst, r, {16: 'b32', 32: 'b64'}[n])
        elif 'hi' in ins.mods:
            wt = f'i{2 * n}'
            m = self.binop('mul', wt, self.cast(ext, lt, a, wt), self.cast(ext, lt, b, wt))
            sh = self.binop('lshr' if not issigned(ty) else 'ashr', wt, m, str(n))
            self.put(ins.dst, self.cast('trunc', wt, sh, lt), ty)
        else:
            self.put(ins.dst, self.binop('mul', lt, a, b), ty)

    def i_mad(self, ins):
        if 'cc' in ins.mods:
            return self._carry(ins, 'madprod', False, True)
        self.need(ins, {'lo', 'hi', 'wide', 'rn', 'ftz'})
        ty = ins.ty
        if isfloat(ty):
            raise Unsupported(f'line {ins.line}: mad.f32 (use fma)')
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        lt, n = llty(ty), bits(ty)
        ext = 'sext' if issigned(ty) else 'zext'
        wt = f'i{2 * n}'
        if 'wide' in ins.mods:
            m = self.binop('mul', wt, self.cast(ext, lt, a, wt), self.cast(ext, lt, b, wt))
            cty = {16: 'b32', 32: 'b64'}[n]
            c = self.get(ins.srcs[2], cty)
            self.put(ins.dst, self.binop('add', wt, m, c), cty)
        else:
            c = self.get(ins.srcs[2], ty)
            if 'hi' in ins.mods:
                m = self.binop('mul', wt, self.cast(ext, lt, a, wt), self.cast(ext, lt, b, wt))
                sh = self.binop('lshr' if not issigned(ty) else 'ashr', wt, m, str(n))
                self.put(ins.dst, self.binop('add', lt, self.cast('trunc', wt, sh, lt), c), ty)
            else:
                self.put(ins.dst, self.binop('add', lt, self.binop('mul', lt, a, b), c), ty)

    def _m24(self, ins, a, b):
        ty = ins.ty
        sg = issigned(ty)

        def x24(v):
            if sg:
                return self.binop('ashr', 'i32', self.binop('shl', 'i32', v, '8'), '8')
            return self.binop('and', 'i32', v, '16777215')
        ext = 'sext' if sg else 'zext'
        m = self.binop('mul', 'i64', self.cast(ext, 'i32', x24(a), 'i64'), self.cast(ext, 'i32', x24(b), 'i64'))
        if 'hi' in ins.mods:
            m = self.binop('lshr', 'i64', m, '16')
        return self.cast('trunc', 'i64', m, 'i32')

    def i_mul24(self, ins):
        self.need(ins, {'lo', 'hi'})
        a, b = (self.get(s, ins.ty) for s in ins.srcs[:2])
        self.put(ins.dst, self._m24(ins, a, b), ins.ty)

    def i_mad24(self, ins):
        self.need(ins, {'lo', 'hi'})
        a, b, c = (self.get(s, ins.ty) for s in ins.srcs[:3])
        self.put(ins.dst, self.binop('add', 'i32', self._m24(ins, a, b), c), ins.ty)

    def _bf16_fma(self, a, b, c, ty):
        """correctly rounded bf16 fma (no AMD instruction; LLVM's f32 promotion double-rounds): exact product + TwoSum + round-to-odd + one rounding.
        .bf16x2 works lane by lane."""
        if ty == 'bf16x2':
            lanes = []
            for i in (0, 1):
                x = [self.t() for _ in range(3)]
                for t_, v in zip(x, (a, b, c)):
                    self.w(f'{t_} = extractelement <2 x bfloat> {v}, i32 {i}')
                lanes.append(self._bf16_fma(x[0], x[1], x[2], 'bf16'))
            v0 = self.op_insert('<2 x bfloat>', 'poison', 'bfloat', lanes[0], 0)
            return self.op_insert('<2 x bfloat>', v0, 'bfloat', lanes[1], 1)
        da, db, dc = [self.cast('fpext', 'bfloat', v, 'double') for v in (a, b, c)]
        p = self.binop('fmul', 'double', da, db)                       # exact (8 x 8 bit significands)
        sm = self.binop('fadd', 'double', p, dc)
        bb = self.binop('fsub', 'double', sm, p)
        e1 = self.binop('fsub', 'double', p, self.binop('fsub', 'double', sm, bb))
        e2 = self.binop('fsub', 'double', dc, bb)
        err = self.binop('fadd', 'double', e1, e2)                    # TwoSum: p + c = sm + err exactly
        bi = self.bitcast(sm, 'double', 'i64')
        lsb = self.binop('and', 'i64', bi, '1')
        even = self.t()
        self.w(f'{even} = icmp eq i64 {lsb}, 0')
        nz = self.t()
        self.w(f'{nz} = fcmp one double {err}, 0.0')
        same = self.t()
        self.w(f'{same} = fcmp ogt double {self.binop("fmul", "double", err, sm)}, 0.0')    # err has the sign of sm: the true value is further out
        up = self.t()
        self.w(f'{up} = select i1 {same}, i64 1, i64 -1')
        adj = self.binop('add', 'i64', bi, up)
        need = self.binop('and', 'i1', nz, even)
        bo = self.t()
        self.w(f'{bo} = select i1 {need}, i64 {adj}, i64 {bi}')
        sodd = self.bitcast(bo, 'i64', 'double')       # an inexact sum now has an odd last bit: a sticky bit for the narrowing below
        return self.cast('fptrunc', 'float', self._f64_to_f32_odd(sodd), 'bfloat')

    def i_fma(self, ins):
        self.need(ins, {'rn', 'rz', 'rm', 'rp', 'ftz', 'sat'})
        ty = ins.ty
        if not isfloat(ty):
            raise Unsupported('fma on integers')
        lt = llty(ty)
        a, b, c = (self.fget(ins, s, ty) for s in ins.srcs[:3])
        sfx = fsfx(ty)
        rm = self.rnd(ins)
        if ty in ('bf16', 'bf16x2') and rm in (None, 'rn'):
            self.fput(ins, ins.dst, self._bf16_fma(a, b, c, ty), ty)
            return
        if rm in ('rz', 'rm', 'rp'):
            if bits(ty) != 32:
                raise Unsupported(f'line {ins.line}: directed-rounding fma.f64 `{ins.text}`')
            # a*b is exact in f64 (48 bits); TwoSum with c gives exact = s + e; RN32(s) then adjusted by sign(exact - r32)
            fa, fb, fc = (self.cast('fpext', 'float', v, 'double') for v in (a, b, c))
            p = self.binop('fmul', 'double', fa, fb)
            s = self.binop('fadd', 'double', p, fc)
            bb = self.binop('fsub', 'double', s, p)
            ea = self.binop('fsub', 'double', s, bb)
            e1 = self.binop('fsub', 'double', p, ea)
            e2 = self.binop('fsub', 'double', fc, bb)
            e = self.binop('fadd', 'double', e1, e2)
            r32 = self.cast('fptrunc', 'double', s, 'float')
            rd = self.cast('fpext', 'float', r32, 'double')
            tdiff = self.binop('fsub', 'double', s, rd)
            u = self.binop('fadd', 'double', tdiff, e)       # sign of (exact - r32)
            gt = self.t()
            self.w(f'{gt} = fcmp ogt double {u}, 0.0')
            lt_ = self.t()
            self.w(f'{lt_} = fcmp olt double {u}, 0.0')
            neg = self.t()
            self.w(f'{neg} = select i1 {lt_}, float -1.0, float 0.0')
            ef = self.t()
            self.w(f'{ef} = select i1 {gt}, float 1.0, float {neg}')
            fin = self.binop('and', 'i1', self.binop('and', 'i1', self.isfinite(a, 'float'), self.isfinite(b, 'float')),
                             self.isfinite(c, 'float'))
            res = self.dir_adjust(r32, ef, ty, rm, fin)
            if rm == 'rm':
                res = self.zero_fix(res, u, p, fc, 'double') if False else self._fma_zero_fix(res, u, p, fc)
            self.fput(ins, ins.dst, res, ty)
            return
        r = self.icall(lt, f'llvm.fma.{sfx}', [(lt, a), (lt, b), (lt, c)])
        self.fput(ins, ins.dst, r, ty)

    # ---- NVIDIA MUFU, bit for bit (ptxtrans/mufu.py): the PTX .approx forms as ptxas expands them around the one instruction
    # (pantheonsim docs/numerics/math-functions.md). --mufu fast keeps the AMD hardware instructions (v_rcp_f32, v_exp_f32, ...).
    def _exact(self):
        return WARP_OPTS.get('mufu', 'exact') == 'exact'

    def _mufu(self, op, v):
        """v: a float value; returns the float the NVIDIA MUFU.<op> gives for it"""
        self.intr.add(f'@@mufu:{op}')
        i = self.bitcast(v, 'float', 'i32')
        r = self.t()
        self.w(f'{r} = call i32 @xv_mufu_{op}(i32 {i})')
        return self.bitcast(r, 'i32', 'float')

    def _mufu64(self, op, v):
        self.intr.add(f'@@mufu:{op}')
        i = self.bitcast(v, 'double', 'i64')
        hi = self.t()
        self.w(f'{hi} = lshr i64 {i}, 32')
        h32 = self.t()
        self.w(f'{h32} = trunc i64 {hi} to i32')
        r = self.t()
        self.w(f'{r} = call i32 @xv_mufu_{op}(i32 {h32})')
        r64 = self.t()
        self.w(f'{r64} = zext i32 {r} to i64')
        sh = self.binop('shl', 'i64', r64, '32')
        return self.bitcast(sh, 'i64', 'double')

    def _canon_nan(self, v):
        c = self.t()
        self.w(f'{c} = fcmp uno float {v}, {v}')
        return self._fsel(c, '0x7FFFFFFFE0000000', v)

    def _fabs_lt(self, v, lim_hex):
        a = self.icall('float', 'llvm.fabs.f32', [('float', v)])
        c = self.t()
        self.w(f'{c} = fcmp olt float {a}, {lim_hex}')
        return c

    def _fabs_gt(self, v, lim_hex):
        a = self.icall('float', 'llvm.fabs.f32', [('float', v)])
        c = self.t()
        self.w(f'{c} = fcmp ogt float {a}, {lim_hex}')
        return c

    def _fsel(self, c, a, b):
        r = self.t()
        self.w(f'{r} = select i1 {c}, float {a}, float {b}')
        return r

    def _f64_to_f32_odd(self, d):
        """double -> float with round-to-odd (toward zero, and the lowest bit set when inexact): a following RN to a narrower format is then exact"""
        r = self.cast('fptrunc', 'double', d, 'float')
        rd = self.cast('fpext', 'float', r, 'double')
        ar = self.icall('double', 'llvm.fabs.f64', [('double', rd)])
        ad = self.icall('double', 'llvm.fabs.f64', [('double', d)])
        gt = self.t()
        self.w(f'{gt} = fcmp ogt double {ar}, {ad}')
        ri = self.bitcast(r, 'float', 'i32')
        r1 = self.binop('sub', 'i32', ri, '1')
        rz = self.t()
        self.w(f'{rz} = select i1 {gt}, i32 {r1}, i32 {ri}')
        rzf = self.bitcast(rz, 'i32', 'float')
        rzd = self.cast('fpext', 'float', rzf, 'double')
        inex = self.t()
        self.w(f'{inex} = fcmp une double {rzd}, {d}')
        odd = self.binop('or', 'i32', rz, '1')
        out = self.t()
        self.w(f'{out} = select i1 {inex}, i32 {odd}, i32 {rz}')
        return self.bitcast(out, 'i32', 'float')

    def _fmul_rz(self, a, b):
        """FMUL.RZ: the exact product (f64) cut toward zero"""
        da, db = self.cast('fpext', 'float', a, 'double'), self.cast('fpext', 'float', b, 'double')
        d = self.binop('fmul', 'double', da, db)
        r = self.cast('fptrunc', 'double', d, 'float')
        rd = self.cast('fpext', 'float', r, 'double')
        ar = self.icall('double', 'llvm.fabs.f64', [('double', rd)])
        ad = self.icall('double', 'llvm.fabs.f64', [('double', d)])
        gt = self.t()
        self.w(f'{gt} = fcmp ogt double {ar}, {ad}')
        ri = self.bitcast(r, 'float', 'i32')
        r1 = self.binop('sub', 'i32', ri, '1')
        s_ = self.t()
        self.w(f'{s_} = select i1 {gt}, i32 {r1}, i32 {ri}')
        return self.bitcast(s_, 'i32', 'float')

    def _scaled_unary(self, ins, op, scale_in, scale_out, how):
        """x -> (|x| < FLT_MIN ? MUFU(x * scale_in) (*|+) scale_out : MUFU(x)), the non-ftz .approx.f32 forms"""
        x = self.fget(ins, ins.srcs[0], 'f32')
        plain = self._mufu(op, x)
        if 'ftz' in ins.mods:
            return plain
        small = self._fabs_lt(x, FLT_MIN_HEX)
        sc = self._mufu(op, self.binop('fmul', 'float', x, scale_in))
        sc = self.binop('fmul' if how == 'mul' else 'fadd', 'float', sc, scale_out)
        return self._fsel(small, sc, plain)

    def i_div(self, ins):
        self.need(ins, {'rn', 'approx', 'full', 'ftz'})
        ty = ins.ty
        if isfloat(ty):
            a, b = (self.fget(ins, s, ty) for s in ins.srcs[:2])
            if ty == 'f32' and self._exact() and ('approx' in ins.mods or 'full' in ins.mods):
                ftz = 'ftz' in ins.mods

                def mul(x, y):
                    r = self.binop('fmul', 'float', x, y)
                    return self.flush(r) if ftz else r
                if 'full' in ins.mods:       # |b| > 2^126: both operands * 0.25
                    big = self._fabs_gt(b, '0x47D0000000000000')
                    a = self._fsel(big, mul(a, '0.25'), a)
                    b = self._fsel(big, mul(b, '0.25'), b)
                if not ftz:                  # |b| < FLT_MIN: both operands * 2^24
                    small = self._fabs_lt(b, FLT_MIN_HEX)
                    a = self._fsel(small, mul(a, '16777216.0'), a)
                    b = self._fsel(small, mul(b, '16777216.0'), b)
                r = self._canon_nan(mul(a, self._mufu('rcp', b)))   # NVIDIA's FMUL returns the canonical NaN 0x7fffffff for any NaN operand
                self.fput(ins, ins.dst, r, ty)
                return
            r = self.binop('fdiv', llty(ty), a, b)
            self.fput(ins, ins.dst, r, ty)
        else:
            self._arith(ins, 'sdiv' if issigned(ty) else 'udiv')

    def i_rem(self, ins):
        self._arith(ins, 'srem' if issigned(ins.ty) else 'urem')

    def i_rcp(self, ins):
        self.need(ins, {'rn', 'approx', 'ftz'})
        ty, lt = ins.ty, llty(ins.ty)
        if 'approx' in ins.mods and self._exact() and ty in ('f32', 'f64'):
            if ty == 'f64':
                if 'ftz' not in ins.mods:
                    raise Unsupported(f'line {ins.line}: rcp.approx.f64 without .ftz (ptxas rejects it too)')
                a = self.get(ins.srcs[0], ty)
                self.put(ins.dst, self._mufu64('rcp64h', a), ty)
                return
            x = self.fget(ins, ins.srcs[0], ty)
            if 'ftz' in ins.mods:
                r = self._mufu('rcp', x)
            else:       # s = 2^24 below FLT_MIN, 0.25 above 2^126, else 1:  s * MUFU.RCP(x * s)
                small = self._fabs_lt(x, FLT_MIN_HEX)
                big = self._fabs_gt(x, '0x47D0000000000000')
                sv = self._fsel(small, '16777216.0', self._fsel(big, '0.25', '1.0'))
                r = self.binop('fmul', 'float', sv, self._mufu('rcp', self.binop('fmul', 'float', x, sv)))
            self.fput(ins, ins.dst, r, ty)
            return
        a = self.fget(ins, ins.srcs[0], ty)
        if 'approx' in ins.mods:
            sfx = fsfx(ty)
            r = self.icall(lt, f'llvm.amdgcn.rcp.{sfx}', [(lt, a)])
        else:
            r = self.binop('fdiv', lt, '1.0', a)
        self.fput(ins, ins.dst, r, ty)

    def i_sqrt(self, ins):
        self.need(ins, {'rn', 'approx', 'ftz'})
        ty, lt = ins.ty, llty(ins.ty)
        if 'approx' in ins.mods and ty == 'f32' and self._exact():
            r = self._scaled_unary(ins, 'sqrt', '16777216.0', '0x3F30000000000000', 'mul')   # * 2^-12
            self.fput(ins, ins.dst, r, ty)
            return
        a = self.fget(ins, ins.srcs[0], ty)
        sfx = fsfx(ty)
        if 'approx' in ins.mods and bits(ty) == 32:
            r = self.icall(lt, 'llvm.amdgcn.sqrt.f32', [(lt, a)])
        else:
            r = self.icall(lt, f'llvm.sqrt.{sfx}', [(lt, a)])
        self.fput(ins, ins.dst, r, ty)

    def i_rsqrt(self, ins):
        self.need(ins, {'approx', 'ftz'})
        ty, lt = ins.ty, llty(ins.ty)
        if self._exact() and ty == 'f32':
            r = self._scaled_unary(ins, 'rsq', '16777216.0', '4096.0', 'mul')
            self.fput(ins, ins.dst, r, ty)
            return
        if self._exact() and ty == 'f64' and 'ftz' in ins.mods:
            self.put(ins.dst, self._mufu64('rsq64h', self.get(ins.srcs[0], ty)), ty)
            return
        a = self.fget(ins, ins.srcs[0], ty)
        sfx = fsfx(ty)
        r = self.icall(lt, f'llvm.amdgcn.rsq.{sfx}', [(lt, a)])
        self.fput(ins, ins.dst, r, ty)

    def _unary_f32(self, ins, intr, scale=None, exact=None):
        self.need(ins, {'approx', 'ftz'})
        if ins.ty != 'f32':
            raise Unsupported(f'line {ins.line}: {ins.op}.{ins.ty}')
        if exact is not None and self._exact():
            r = exact(ins)
            self.fput(ins, ins.dst, r, 'f32')
            return
        a = self.fget(ins, ins.srcs[0], 'f32')
        if scale:
            a = self.binop('fmul', 'float', a, scale)
        r = self.icall('float', intr, [('float', a)])
        self.fput(ins, ins.dst, r, 'f32')

    def _ex2_exact(self, ins):
        x = self.fget(ins, ins.srcs[0], 'f32')
        plain = self._mufu('ex2', x)
        if 'ftz' in ins.mods:
            return plain
        lo = self.t()
        self.w(f'{lo} = fcmp olt float {x}, -126.0')
        h = self._mufu('ex2', self.binop('fmul', 'float', x, '0.5'))
        return self._fsel(lo, self.binop('fmul', 'float', h, h), plain)

    def _lg2_exact(self, ins):
        return self._scaled_unary(ins, 'lg2', '16777216.0', '-24.0', 'add')

    def _sincos_exact(self, op):
        def f(ins):
            x = self.fget(ins, ins.srcs[0], 'f32')
            return self._mufu(op, self._fmul_rz(x, '0x3FC45F3060000000'))   # 1/(2 pi) as a float (rounded to nearest), multiplied RZ
        return f

    def _mufu_half(self, ins, op):
        """ex2/tanh .approx on .f16 / .f16x2: MUFU.<op>.F16 (widen, f32 unit, cut toward zero), per half"""
        self.need(ins, {'approx', 'ftz'})
        self.intr.add(f'@@mufu:h_{op}')
        if ins.ty == 'f16':
            h = self.resize(self.get(ins.srcs[0], 'b16'), 'i16', 'i32')
            r = self.t()
            self.w(f'{r} = call i32 @xv_mufu_h_{op}(i32 {h})')
            self.put(ins.dst, self.resize(r, 'i32', 'i16'), 'b16')
        elif ins.ty == 'f16x2':
            w = self.get(ins.srcs[0], 'b32')
            lo = self.t()
            self.w(f'{lo} = call i32 @xv_mufu_h_{op}(i32 {w})')            # the callee masks to the low 16 bits
            hi_in = self.binop('lshr', 'i32', w, '16')
            hi = self.t()
            self.w(f'{hi} = call i32 @xv_mufu_h_{op}(i32 {hi_in})')
            self.put(ins.dst, self.binop('or', 'i32', lo, self.binop('shl', 'i32', hi, '16')), 'b32')
        else:
            raise Unsupported(f'line {ins.line}: {ins.op}.{ins.ty}')

    def i_ex2(self, ins):
        if ins.ty in ('f16', 'f16x2'):
            if not self._exact():
                raise Unsupported(f'line {ins.line}: ex2.approx.{ins.ty} needs --mufu exact')
            return self._mufu_half(ins, 'ex2')
        self._unary_f32(ins, 'llvm.amdgcn.exp2.f32', exact=self._ex2_exact)

    def i_lg2(self, ins):
        self._unary_f32(ins, 'llvm.amdgcn.log.f32', exact=self._lg2_exact)

    def i_sin(self, ins):  # v_sin_f32 takes revolutions
        self._unary_f32(ins, 'llvm.amdgcn.sin.f32', '0x3FC45F3060000000', exact=self._sincos_exact('sin'))

    def i_cos(self, ins):
        self._unary_f32(ins, 'llvm.amdgcn.cos.f32', '0x3FC45F3060000000', exact=self._sincos_exact('cos'))

    def i_tanh(self, ins):
        self.need(ins, {'approx'})
        if ins.ty in ('f16', 'f16x2'):
            if not self._exact():
                raise Unsupported(f'line {ins.line}: tanh.approx.{ins.ty} needs --mufu exact')
            return self._mufu_half(ins, 'tanh')
        if ins.ty != 'f32':
            raise Unsupported(f'line {ins.line}: tanh.{ins.ty}')
        x = self.get(ins.srcs[0], 'f32')
        if self._exact():
            self.put(ins.dst, self._mufu('tanh', x), 'f32')
        else:
            raise Unsupported(f'line {ins.line}: tanh.approx.f32 needs --mufu exact')

    def _minmax(self, ins, kind):
        self.need(ins, {'ftz'})
        ty = ins.ty
        lt = llty(ty)
        if isfloat(ty):
            a, b = (self.fget(ins, s, ty) for s in ins.srcs[:2])
            nm = {'min': 'minnum', 'max': 'maxnum'}[kind]
            sfx = fsfx(ty)
            r = self.icall(lt, f'llvm.{nm}.{sfx}', [(lt, a), (lt, b)])
            self.fput(ins, ins.dst, r, ty)
        else:
            a, b = (self.get(s, ty) for s in ins.srcs[:2])
            nm = {'min': ('smin', 'umin'), 'max': ('smax', 'umax')}[kind][0 if issigned(ty) else 1]
            self.put(ins.dst, self.icall(lt, f'llvm.{nm}.{lt}', [(lt, a), (lt, b)]), ty)

    def i_min(self, ins):
        self._minmax(ins, 'min')

    def i_max(self, ins):
        self._minmax(ins, 'max')

    def _shift(self, ins, kind):
        self.need(ins, set())
        ty = ins.ty
        lt, n = llty(ty), bits(ty)
        a = self.get(ins.srcs[0], ty)
        amt = self.get(ins.srcs[1], 'u32')
        if n < 32:
            amt = self.cast('trunc', 'i32', amt, lt)
        elif n > 32:
            amt = self.cast('zext', 'i32', amt, lt)
        ov = self.t()
        self.w(f'{ov} = icmp uge {lt} {amt}, {n}')
        if kind == 'shl' or not issigned(ty):
            sh = self.binop('shl' if kind == 'shl' else 'lshr', lt, a, self.binop('and', lt, amt, str(n - 1)))
            r = self.t()
            self.w(f'{r} = select i1 {ov}, {lt} 0, {lt} {sh}')
        else:
            amt2 = self.t()
            self.w(f'{amt2} = select i1 {ov}, {lt} {n - 1}, {lt} {amt}')
            r = self.binop('ashr', lt, a, amt2)
        self.put(ins.dst, r, ty)

    def i_shl(self, ins):
        self._shift(ins, 'shl')

    def i_shr(self, ins):
        self._shift(ins, 'shr')

    _ICMP = {'eq': 'eq', 'ne': 'ne', 'lt': 'slt', 'le': 'sle', 'gt': 'sgt', 'ge': 'sge',
             'lo': 'ult', 'ls': 'ule', 'hi': 'ugt', 'hs': 'uge'}
    _FCMP = {'eq': 'oeq', 'ne': 'one', 'lt': 'olt', 'le': 'ole', 'gt': 'ogt', 'ge': 'oge',
             'equ': 'ueq', 'neu': 'une', 'ltu': 'ult', 'leu': 'ule', 'gtu': 'ugt', 'geu': 'uge',
             'num': 'ord', 'nan': 'uno'}

    def i_setp(self, ins):
        cmpm = [m for m in ins.mods if m in self._FCMP or m in self._ICMP]
        comb = [m for m in ins.mods if m in ('and', 'or', 'xor')]
        self.need(ins, set(self._FCMP) | set(self._ICMP) | {'ftz', 'and', 'or', 'xor'})
        if len(cmpm) != 1 or len(comb) > 1:
            raise Unsupported(f'line {ins.line}: setp compare `{ins.text}`')
        c, ty = cmpm[0], ins.ty
        a, b = (self.fget(ins, s, ty) for s in ins.srcs[:2])
        t = self.t()
        if isfloat(ty):
            self.w(f'{t} = fcmp {self._FCMP[c]} {llty(ty)} {a}, {b}')
        else:
            p = self._ICMP[c]
            if not issigned(ty) and p in ('slt', 'sle', 'sgt', 'sge'):
                p = 'u' + p[1:]
            self.w(f'{t} = icmp {p} {llty(ty)} {a}, {b}')
        if comb:
            t = self.binop(comb[0], 'i1', t, self.get(ins.srcs[2], 'pred'))
        self.put(ins.dst, t, 'pred')

    def i_selp(self, ins):
        ty = ins.ty
        a, b = self.get(ins.srcs[0], ty), self.get(ins.srcs[1], ty)
        p = self.get(ins.srcs[2], 'pred')
        t = self.t()
        self.w(f'{t} = select i1 {p}, {llty(ty)} {a}, {llty(ty)} {b}')
        self.put(ins.dst, t, ty)

    def op_insert(self, vt, vec, et, e, i):
        t = self.t()
        self.w(f'{t} = insertelement {vt} {vec}, {et} {e}, i32 {i}')
        return t

    def i_cvt(self, ins):
        tys = [m for m in ins.mods if m in TYPES]
        self.need(ins, {'rn', 'rz', 'rm', 'rp', 'rzi', 'rni', 'rmi', 'rpi', 'sat', 'ftz'})
        if len(tys) != 2:
            raise Unsupported(f'line {ins.line}: cvt `{ins.text}`')
        d, s = tys
        ld, ls = llty(d), llty(s)
        if d in ('f16x2', 'bf16x2'):          # cvt.rn.f16x2.f32 d, a, b: a -> upper half, b -> lower half
            if s != 'f32' or len(ins.srcs) != 2 or self.rnd(ins) not in (None, 'rn'):
                raise Unsupported(f'line {ins.line}: cvt `{ins.text}`')
            hl = 'half' if d == 'f16x2' else 'bfloat'
            a, b = (self.canon_half(self.cast('fptrunc', 'float', self.get(x, 'f32'), hl), 'f16' if d == 'f16x2' else 'bf16') for x in ins.srcs[:2])
            v0 = self.op_insert(ld, 'poison', hl, b, 0)
            v1 = self.op_insert(ld, v0, hl, a, 1)
            self.put(ins.dst, v1, d)
            return
        if isfloat(d) and isfloat(s) and bits(d) == bits(s) and d != s:
            raise Unsupported(f'line {ins.line}: cvt between {s} and {d} `{ins.text}`')
        v = self.get(ins.srcs[0], s, trunc=True)
        if 'ftz' in ins.mods and s == 'f32':
            v = self.flush(v)
        mods = set(ins.mods)
        irnd = next((m for m in ('rzi', 'rni', 'rmi', 'rpi') if m in mods), None)
        frnd = next((m for m in ('rz', 'rm', 'rp') if m in mods), None)
        sfx_s = fsfx(s)
        if isfloat(d) and not isfloat(s):
            if frnd and bits(d) == 32:
                if bits(s) > 32:
                    raise Unsupported(f'line {ins.line}: directed int->float cvt from 64-bit `{ins.text}`')
                dv = self.cast('sitofp' if issigned(s) else 'uitofp', ls, v, 'double')
                r = self.cast('fptrunc', 'double', dv, 'float')
                rd = self.cast('fpext', 'float', r, 'double')
                diff = self.binop('fsub', 'double', dv, rd)
                gt = self.t()
                self.w(f'{gt} = fcmp ogt double {diff}, 0.0')
                lt_ = self.t()
                self.w(f'{lt_} = fcmp olt double {diff}, 0.0')
                ng = self.t()
                self.w(f'{ng} = select i1 {lt_}, float -1.0, float 0.0')
                e = self.t()
                self.w(f'{e} = select i1 {gt}, float 1.0, float {ng}')
                r = self.dir_adjust(r, e, 'f32', frnd, 'true')
            else:
                r = self.cast('sitofp' if issigned(s) else 'uitofp', ls, v, ld)
        elif isfloat(s) and not isfloat(d):
            if irnd is None:
                raise Unsupported(f'line {ins.line}: float->int cvt needs .rzi/.rni/.rmi/.rpi')
            if irnd != 'rzi':
                nm = {'rni': 'roundeven', 'rmi': 'floor', 'rpi': 'ceil'}[irnd]
                v = self.icall(ls, f'llvm.{nm}.{sfx_s}', [(ls, v)])
            nm = 'fptosi.sat' if issigned(d) else 'fptoui.sat'
            self.decl(ld, f'llvm.{nm}.{ld}.{ls}', [ls])
            r = self.call(ld, f'llvm.{nm}.{ld}.{ls}', [(ls, v)])
        elif isfloat(s) and isfloat(d):
            if bits(d) == bits(s):
                r = v
                if irnd:
                    nm = {'rzi': 'trunc', 'rni': 'roundeven', 'rmi': 'floor', 'rpi': 'ceil'}[irnd]
                    r = self.icall(ls, f'llvm.{nm}.{sfx_s}', [(ls, v)])
                if 'sat' in mods:
                    gt = self.t()
                    self.w(f'{gt} = fcmp ogt {ls} {r}, 0.0')
                    p = self.t()
                    self.w(f'{p} = select i1 {gt}, {ls} {r}, {ls} 0.0')
                    lt1 = self.t()
                    self.w(f'{lt1} = fcmp olt {ls} {p}, 1.0')
                    r = self.t()
                    self.w(f'{r} = select i1 {lt1}, {ls} {p}, {ls} 1.0')
            elif bits(d) > bits(s):
                r = self.cast('fpext', ls, v, ld)
                if s in ('f16', 'bf16'):
                    r = self._canon_nan(r) if s == 'f16' else r      # NVIDIA: cvt.f32.f16 of any NaN -> 0x7fffffff; cvt.f32.bf16 is a shift (payload kept)
            else:
                r = self.cast('fptrunc', ls, v, ld)
                if d in ('f16', 'bf16'):
                    r = self.canon_half(r, d)
                if frnd:
                    back = self.cast('fpext', ld, r, ls)
                    diff = self.binop('fsub', ls, v, back)
                    gt = self.t()
                    self.w(f'{gt} = fcmp ogt {ls} {diff}, 0.0')
                    lt_ = self.t()
                    self.w(f'{lt_} = fcmp olt {ls} {diff}, 0.0')
                    ng = self.t()
                    self.w(f'{ng} = select i1 {lt_}, {ld} -1.0, {ld} 0.0')
                    e = self.t()
                    self.w(f'{e} = select i1 {gt}, {ld} 1.0, {ld} {ng}')
                    r = self.dir_adjust(r, e, d, frnd, self.isfinite(v, ls))
        else:
            if bits(d) == bits(s):
                r = v
            elif bits(d) > bits(s):
                r = self.cast('sext' if issigned(s) else 'zext', ls, v, ld)
            else:
                r = self.cast('trunc', ls, v, ld)
        self.put(ins.dst, r, d)

    # ---- bit manipulation ---------------------------------------------------
    def i_popc(self, ins):
        ty, lt = ins.ty, llty(ins.ty)
        a = self.get(ins.srcs[0], ty)
        r = self.icall(lt, f'llvm.ctpop.{lt}', [(lt, a)])
        self.put(ins.dst, self.resize(r, lt, 'i32'), 'b32')

    def i_clz(self, ins):
        ty, lt = ins.ty, llty(ins.ty)
        a = self.get(ins.srcs[0], ty)
        r = self.icall(lt, f'llvm.ctlz.{lt}', [(lt, a), ('i1', 'false')])
        self.put(ins.dst, self.resize(r, lt, 'i32'), 'b32')

    def i_brev(self, ins):
        ty, lt = ins.ty, llty(ins.ty)
        a = self.get(ins.srcs[0], ty)
        self.put(ins.dst, self.icall(lt, f'llvm.bitreverse.{lt}', [(lt, a)]), ty)

    def i_bfe(self, ins):
        ty, lt, n = ins.ty, llty(ins.ty), bits(ins.ty)
        a = self.get(ins.srcs[0], ty)
        pos = self.binop('and', lt, self.resize(self.get(ins.srcs[1], 'u32'), 'i32', lt), '255')
        ln = self.binop('and', lt, self.resize(self.get(ins.srcs[2], 'u32'), 'i32', lt), '255')
        ovp = self.t()
        self.w(f'{ovp} = icmp uge {lt} {pos}, {n}')
        if issigned(ty):
            sh = self.t()
            self.w(f'{sh} = select i1 {ovp}, {lt} {n - 1}, {lt} {pos}')
            x = self.binop('ashr', lt, a, sh)
            k = self.binop('sub', lt, str(n), ln)
            okz = self.t()
            self.w(f'{okz} = icmp eq {lt} {ln}, 0')
            kc = self.t()
            self.w(f'{kc} = icmp uge {lt} {k}, {n}')
            ks = self.t()
            self.w(f'{ks} = select i1 {kc}, {lt} 0, {lt} {k}')
            y = self.binop('ashr', lt, self.binop('shl', lt, x, ks), ks)
            r = self.t()
            self.w(f'{r} = select i1 {okz}, {lt} 0, {lt} {y}')
        else:
            sh = self.binop('and', lt, pos, str(n - 1))
            x = self.binop('lshr', lt, a, sh)
            x2 = self.t()
            self.w(f'{x2} = select i1 {ovp}, {lt} 0, {lt} {x}')
            lc = self.t()
            self.w(f'{lc} = icmp uge {lt} {ln}, {n}')
            m = self.binop('sub', lt, self.binop('shl', lt, '1', self.binop('and', lt, ln, str(n - 1))), '1')
            m2 = self.t()
            self.w(f'{m2} = select i1 {lc}, {lt} -1, {lt} {m}')
            r = self.binop('and', lt, x2, m2)
        self.put(ins.dst, r, ty)

    def i_bfi(self, ins):
        ty, lt, n = ins.ty, llty(ins.ty), bits(ins.ty)
        f = self.get(ins.srcs[0], ty)
        base = self.get(ins.srcs[1], ty)
        pos = self.binop('and', lt, self.resize(self.get(ins.srcs[2], 'u32'), 'i32', lt), '255')
        ln = self.binop('and', lt, self.resize(self.get(ins.srcs[3], 'u32'), 'i32', lt), '255')
        lc = self.t()
        self.w(f'{lc} = icmp uge {lt} {ln}, {n}')
        m = self.binop('sub', lt, self.binop('shl', lt, '1', self.binop('and', lt, ln, str(n - 1))), '1')
        m2 = self.t()
        self.w(f'{m2} = select i1 {lc}, {lt} -1, {lt} {m}')
        pc = self.t()
        self.w(f'{pc} = icmp uge {lt} {pos}, {n}')
        psh = self.binop('and', lt, pos, str(n - 1))
        fm = self.binop('shl', lt, self.binop('and', lt, f, m2), psh)
        mm = self.binop('shl', lt, m2, psh)
        res = self.binop('or', lt, fm, self.binop('and', lt, base, self.binop('xor', lt, mm, '-1')))
        r = self.t()
        self.w(f'{r} = select i1 {pc}, {lt} {base}, {lt} {res}')
        self.put(ins.dst, r, ty)

    def i_prmt(self, ins):
        self.need(ins, set())
        if ins.ty not in ('b32', 'u32', 's32'):
            raise Unsupported(f'line {ins.line}: prmt.{ins.ty}')
        a = self.get(ins.srcs[0], 'b32')
        b = self.get(ins.srcs[1], 'b32')
        c = self.get(ins.srcs[2], 'b32')
        comb = self.binop('or', 'i64', self.cast('zext', 'i32', a, 'i64'),
                          self.binop('shl', 'i64', self.cast('zext', 'i32', b, 'i64'), '32'))
        res = '0'
        for k in range(4):
            sel = self.binop('and', 'i32', self.binop('lshr', 'i32', c, str(4 * k)), '15')
            idx = self.binop('and', 'i32', sel, '7')
            sh = self.binop('shl', 'i32', idx, '3')
            byte = self.binop('and', 'i64', self.binop('lshr', 'i64', comb, self.cast('zext', 'i32', sh, 'i64')), '255')
            b32 = self.cast('trunc', 'i64', byte, 'i32')
            sgn = self.binop('ashr', 'i32', self.binop('shl', 'i32', b32, '24'), '31')   # 0 or -1 from the byte's msb
            sgn8 = self.binop('and', 'i32', sgn, '255')
            msb = self.t()
            self.w(f'{msb} = icmp ne i32 {self.binop("and", "i32", sel, "8")}, 0')
            val = self.t()
            self.w(f'{val} = select i1 {msb}, i32 {sgn8}, i32 {b32}')
            res = self.binop('or', 'i32', res, self.binop('shl', 'i32', val, str(8 * k))) if k else val
        self.put(ins.dst, res, 'b32')

    def i_shf(self, ins):
        self.need(ins, {'l', 'r', 'wrap', 'clamp'})
        if ins.ty not in ('b32', 'u32'):
            raise Unsupported(f'line {ins.line}: shf.{ins.ty}')
        left = 'l' in ins.mods
        a = self.cast('zext', 'i32', self.get(ins.srcs[0], 'b32'), 'i64')   # low
        b = self.cast('zext', 'i32', self.get(ins.srcs[1], 'b32'), 'i64')   # high
        c = self.get(ins.srcs[2], 'b32')
        if 'clamp' in ins.mods:
            amt = self.icall('i32', 'llvm.umin.i32', [('i32', c), ('i32', '32')])
        else:
            amt = self.binop('and', 'i32', c, '31')
        a64 = self.cast('zext', 'i32', amt, 'i64')
        comb = self.binop('or', 'i64', a, self.binop('shl', 'i64', b, '32'))
        if left:
            r = self.cast('trunc', 'i64', self.binop('lshr', 'i64', self.binop('shl', 'i64', comb, a64), '32'), 'i32')
        else:
            r = self.cast('trunc', 'i64', self.binop('lshr', 'i64', comb, a64), 'i32')
        self.put(ins.dst, r, 'b32')

    # ---- kernel / function --------------------------------------------------
    def emit(self):
        k = self.k
        self.warp_prepare()
        self.contract_prepare()
        body = []
        for b in k.blocks:
            self.out = []
            for ins in b.instrs:
                if self.collect is not None:
                    try:
                        self.instr(ins)
                    except Unsupported as e:
                        key = ins.op + ('.' + '.'.join(ins.mods) if ins.mods else '')
                        self.collect.append((key, str(e), ins.text))
                else:
                    self.instr(ins)
            t = b.term
            if t.kind == 'ret':
                if k.is_func and k.rets and k.rets[0].array is None and len(k.rets) == 1:
                    r = k.rets[0]
                    ptr = self.ptr_pvar(r.name, 0)
                    v = self.t()
                    self.w(f'{v} = load {llty(r.ty)}, ptr addrspace(5) {ptr}, align {max(bits(r.ty) // 8, 1)}')
                    self.w(f'ret {llty(r.ty)} {v}')
                else:
                    self.w('ret void')
            elif t.kind == 'br':
                self.w(f'br label %{self.lab[t.target]}')
            else:
                c = self.get(t.cond, 'pred')
                if t.neg:
                    c = self.binop('xor', 'i1', c, 'true')
                self.w(f'br i1 {c}, label %{self.lab[t.target]}, label %{self.lab[t.fall]}')
            body.append((self.lab[b.label], self.out))
        for p in k.params:
            if p.array is not None and k.is_func:
                msg = f'{k.name}: byte-array parameter of a device function'
                if self.collect is None:
                    raise Unsupported(msg)
                self.collect.append(('param.byval-array-in-func', msg, ''))
        if k.is_func and (len(k.rets) > 1 or (k.rets and k.rets[0].array is not None)):
            msg = f'{k.name}: aggregate return value'
            if self.collect is None:
                raise Unsupported(msg)
            self.collect.append(('func.aggregate-return', msg, ''))
        def argdecl(p):
            if p.array is None:
                return f'{llty(p.ty)} %arg.{self.lsname(p.name)}'
            nbytes = p.array * max(bits(p.ty) // 8, 1)
            return f'ptr addrspace(4) byref([{nbytes} x i8]) align {max(p.align, 1)} %arg.{self.lsname(p.name)}'
        args = ', '.join(argdecl(p) for p in k.params)
        if k.is_func:
            rt = llty(k.rets[0].ty) if (k.rets and k.rets[0].array is None) else 'void'
            o = [f'define internal {rt} {gname(k.name)}({args}) #3 {{', 'entry:']
        else:
            o = [f'define amdgpu_kernel void {gname(k.name)}({args}) #0 {{', 'entry:']
        for r, ty in k.regs.items():
            lt = llty(ty)
            zero = 'false' if lt == 'i1' else ('0.0' if lt in ('float', 'double') else '0')
            o.append(f'  %{self.slot(Reg(r))} = alloca {lt}, align {max(bits(ty) // 8, 1)}, addrspace(5)')
            o.append(f'  store {lt} {zero}, ptr addrspace(5) %{self.slot(Reg(r))}')
        o.append('  %r.__cc = alloca i1, align 1, addrspace(5)')
        o.append('  store i1 false, ptr addrspace(5) %r.__cc')
        for nm, p in self.pvars.items():
            nbytes = (p.array or 1) * max(bits(p.ty) // 8, 1)
            o.append(f'  %pv.{self.lsname(nm)} = alloca [{max(nbytes, 8)} x i8], align 16, addrspace(5)')
        for g in k.local:
            o.append(f'  %lcl.{self.lsname(g.name)} = alloca [{max(g.size, 1)} x i8], align {max(g.align, 1)}, addrspace(5)')
        o += ['  ' + h for h in self.entry_hook]
        o.append(f'  br label %{body[0][0]}')
        for lab, lines in body:
            o.append(f'{lab}:')
            o += lines
        o.append('}')
        return '\n'.join(o)


def _bytes_ll(b):
    return 'c"' + ''.join(chr(c) if 32 <= c < 127 and chr(c) not in '"\\' else f'\\{c:02X}' for c in b) + '"'


def emit_module(mod, cpu='gfx1030', collect=None):
    """collect: optional list; Unsupported instructions are appended as (key, msg, text) instead of raising
    (the returned text is then NOT valid and must not be assembled)."""
    intr = set()
    parts = []
    shared = {}
    for s in mod.shared:
        shared[s.name] = s
    for k in mod.kernels:
        for s in k.shared:
            shared[s.name] = s
    glob = []
    for s in shared.values():
        if s.dynamic:
            glob.append(f'{gname(s.name)} = external addrspace(3) global [0 x i8], align {s.align}')
        else:
            glob.append(f'{gname(s.name)} = internal addrspace(3) global [{s.size} x i8] poison, align {s.align}')
    for g in mod.globals:
        if g.space == 'const':
            init = _bytes_ll(g.init) if g.init is not None else 'zeroinitializer'
            glob.append(f'{gname(g.name)} = addrspace(4) externally_initialized global [{g.size} x i8] {init}, align {g.align}')
        elif g.extern:
            if collect is None:
                raise Unsupported(f'extern global {g.name}')
            collect.append(('global.extern', f'extern global {g.name}', ''))
        else:
            init = _bytes_ll(g.init) if g.init is not None else 'zeroinitializer'
            glob.append(f'{gname(g.name)} = addrspace(1) global [{g.size} x i8] {init}, align {g.align}')
    funcs = {k.name: k for k in mod.kernels if k.is_func}
    for k in mod.kernels:
        lower_guards(k)
        parts.append(KernelEmitter(mod, k, intr, funcs, collect).emit())
    hdr = ['; generated by ptxtrans (spike-a)',
           'target triple = "amdgcn-amd-amdhsa"', '']
    attrs = ['',
             '; ieee f32 denormals, no fast-math: matches PTX without .ftz (.ftz is emulated per instruction)',
             'attributes #0 = { nounwind "amdgpu-flat-work-group-size"="1,1024" '
             '"denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "uniform-work-group-size"="false" }',
             'attributes #1 = { nounwind nocallback nofree nosync willreturn memory(none) }',
             'attributes #2 = { convergent nounwind nocallback nofree willreturn }',
             'attributes #3 = { alwaysinline nounwind "denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" }']
    if '@@printf' in intr:
        glob.append(f'@xv_printf_buf = addrspace(1) global [{KernelEmitter.PRINTF_CAP} x i8] zeroinitializer, align 16')
    mufu_ops = {i[7:] for i in intr if i.startswith('@@mufu:')}
    mufu_ir = [mufu.module_ir(mufu_ops)] if mufu_ops else []
    decls = sorted(i for i in intr if not i.startswith('@@'))
    return '\n'.join(hdr + glob + [''] + parts + [''] + mufu_ir + [''] + decls + attrs) + '\n'
