# Verbatim copy of the M0 emitter (commit ec4c799) used only as the coverage baseline.
"""ir.Module -> LLVM IR text for amdgcn-amd-amdhsa (AMDGPU backend).

Each non-SSA virtual register becomes an `alloca` (addrspace 5); `opt` mem2reg /
default<O2> rebuilds SSA.  Divergent control flow, EXEC masking, s_load of the
kernarg segment, s_waitcnt insertion and wave32 lowering are all done by the
AMDGPU backend: this emitter only has to state PTX semantics in LLVM terms.
"""
import re
from ptxtrans.ir import (Reg, Imm, Special, Sym, Addr, TYPES)
from ptxtrans.passes import lower_guards
from ptxtrans.ptx_parse import Unsupported


def llty(pty):
    kind, bits = TYPES[pty]
    if kind == 'p':
        return 'i1'
    if kind == 'f':
        return 'float' if bits == 32 else 'double'
    return f'i{bits}'


def bits(pty):
    return TYPES[pty][1]


def isfloat(pty):
    return TYPES[pty][0] == 'f'


def issigned(pty):
    return pty.startswith('s')


class KernelEmitter:
    def __init__(self, mod, k, used_intr):
        self.mod, self.k, self.intr = mod, k, used_intr
        self.out = []
        self.n = 0
        self.shared = {s.name for s in mod.shared} | {s.name for s in k.shared}
        self.params = {p.name: p for p in k.params}
        self.lab = {}
        self.implicit = None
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

    def special(self, name):
        kind, ax = name.split('.')
        if kind in ('tid', 'ctaid'):
            nm = 'workitem.id' if kind == 'tid' else 'workgroup.id'
            self.intr.add(f'declare i32 @llvm.amdgcn.{nm}.{ax}() #1')
            t = self.t()
            self.w(f'{t} = call i32 @llvm.amdgcn.{nm}.{ax}()')
            return t
        # hidden kernel arguments (code object v5): block counts i32 @0/4/8,
        # group sizes i16 @12/14/16
        if self.implicit is None:
            self.intr.add('declare ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr() #1')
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

    def get(self, op, pty, want_int_for_float=False):
        """Value of operand `op` as LLVM type llty(pty)."""
        lt = llty(pty)
        if isinstance(op, Reg):
            if op.name not in self.k.regs:
                raise Unsupported(f'undeclared {op.name}')
            st = self.reg_ty(op)
            t = self.t()
            self.w(f'{t} = load {st}, ptr addrspace(5) %{self.slot(op)}')
            if st != lt:
                if TYPES[self.k.regs[op.name]][1] != bits(pty) or lt == 'i1' or st == 'i1':
                    raise Unsupported(f'register {op.name} ({self.k.regs[op.name]}) used as {pty}')
                return self.bitcast(t, st, lt)
            return t
        if isinstance(op, Imm):
            if isfloat(pty):
                if not op.is_float_lit or op.bits != bits(pty):
                    raise Unsupported(f'literal {op} for {pty}')
                return self.bitcast(str(self._sx(op.value, bits(pty))), f'i{bits(pty)}', lt)
            if op.is_float_lit:
                raise Unsupported(f'float literal for {pty}')
            return str(self._sx(op.value, bits(pty)))
        if isinstance(op, Special):
            if lt != 'i32':
                raise Unsupported(f'%{op.name} used as {pty}')
            return self.special(op.name)
        if isinstance(op, Sym) and op.name in self.shared:
            if lt != 'i32':
                raise Unsupported(f'shared symbol {op.name} as {pty}')
            t = self.t()
            self.w(f'{t} = ptrtoint ptr addrspace(3) @{op.name} to i32')
            return t
        raise Unsupported(f'operand {op}')

    @staticmethod
    def _sx(v, nbits):
        v &= (1 << nbits) - 1
        return v - (1 << nbits) if v >> (nbits - 1) else v

    def slot(self, r):
        return 'r.' + re.sub(r'[^A-Za-z0-9_]', '_', r.name)

    def put(self, r, val, pty):
        st = self.reg_ty(r)
        lt = llty(pty)
        if st != lt:
            if TYPES[self.k.regs[r.name]][1] != bits(pty) or st == 'i1' or lt == 'i1':
                raise Unsupported(f'register {r.name} ({self.k.regs[r.name]}) written as {pty}')
            val = self.bitcast(val, lt, st)
        self.w(f'store {st} {val}, ptr addrspace(5) %{self.slot(r)}')

    def binop(self, name, lt, a, b):
        t = self.t()
        self.w(f'{t} = {name} {lt} {a}, {b}')
        return t

    def cast(self, name, a, v, b):
        t = self.t()
        self.w(f'{t} = {name} {a} {v} to {b}')
        return t

    def need(self, ins, ok_mods):
        bad = [m for m in ins.mods if m not in ok_mods and m not in TYPES]
        if bad:
            raise Unsupported(f'line {ins.line}: unsupported modifier(s) {bad} in `{ins.text}`')

    # ---- instruction selection ----------------------------------------
    def instr(self, ins):
        op, ty = ins.op, ins.ty
        fn = getattr(self, f'i_{op}', None)
        if fn is None:
            raise Unsupported(f'line {ins.line}: PTX op `{op}` not implemented: `{ins.text}`')
        fn(ins)

    def i_mov(self, ins):
        self.need(ins, set())
        ty = ins.ty
        if ty == 'pred':
            raise Unsupported('mov.pred')
        s = ins.srcs[0]
        self.put(ins.dst, self.get(s, ty), ty)

    def i_ld(self, ins):
        self.need(ins, {'param', 'global', 'shared', 'nc'})
        ty = ins.ty
        space = [m for m in ins.mods if m in ('param', 'global', 'shared')]
        a = ins.srcs[0]
        if 'param' in space:
            if not (isinstance(a, Addr) and isinstance(a.base, Sym) and a.base.name in self.params):
                raise Unsupported(f'ld.param {a}')
            p = self.params[a.base.name]
            if bits(p.ty) != bits(ty):
                raise Unsupported(f'ld.param.{ty} of .{p.ty} param')
            self.put(ins.dst, self.bitcast(f'%arg.{p.name}', llty(p.ty), llty(ty)), ty)
            return
        ptr, asp = self.ptr(a, space[0] if space else 'generic')
        t = self.t()
        self.w(f'{t} = load {llty(ty)}, ptr{asp} {ptr}, align {bits(ty) // 8}')
        self.put(ins.dst, t, ty)

    def i_st(self, ins):
        self.need(ins, {'global', 'shared'})
        ty = ins.ty
        space = [m for m in ins.mods if m in ('global', 'shared')]
        ptr, asp = self.ptr(ins.srcs[0], space[0] if space else 'generic')
        v = self.get(ins.srcs[1], ty)
        self.w(f'store {llty(ty)} {v}, ptr{asp} {ptr}, align {bits(ty) // 8}')

    def ptr(self, a, space):
        if not isinstance(a, Addr):
            raise Unsupported(f'address operand {a}')
        if space == 'shared':
            asp, ity = ' addrspace(3)', 'i32'
        elif space == 'global':
            asp, ity = ' addrspace(1)', 'i64'
        else:
            asp, ity = '', 'i64'
        if isinstance(a.base, Sym):
            if space != 'shared' or a.base.name not in self.shared:
                raise Unsupported(f'symbol address {a.base.name} in .{space}')
            p = self.t()
            self.w(f'{p} = getelementptr inbounds i8, ptr addrspace(3) @{a.base.name}, i32 {a.offset}')
            return p, asp
        ty = 'u32' if ity == 'i32' else 'u64'
        base = self.get(a.base, ty)
        if a.offset:
            base = self.binop('add', ity, base, str(a.offset))
        t = self.t()
        self.w(f'{t} = inttoptr {ity} {base} to ptr{asp}')
        return t, asp

    def i_cvta(self, ins):
        self.need(ins, {'to', 'global'})
        if 'to' in ins.mods and 'global' in ins.mods and ins.ty in ('u64', 's64', 'b64'):
            # generic -> global is the identity on AMD flat/global VA for device memory
            self.put(ins.dst, self.get(ins.srcs[0], ins.ty), ins.ty)
        else:
            raise Unsupported(f'line {ins.line}: cvta form `{ins.text}`')

    def _arith(self, ins, iname, fname=None, allow=()):
        self.need(ins, set(allow) | {'rn'})
        ty = ins.ty
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        if isfloat(ty):
            if fname is None:
                raise Unsupported(f'{ins.op}.{ty}')
            r = self.binop(fname, llty(ty), a, b)
        else:
            r = self.binop(iname, llty(ty), a, b)
        self.put(ins.dst, r, ty)

    def i_add(self, ins):
        self._arith(ins, 'add', 'fadd')

    def i_sub(self, ins):
        self._arith(ins, 'sub', 'fsub')

    def i_and(self, ins):
        self._arith(ins, 'and')

    def i_or(self, ins):
        self._arith(ins, 'or')

    def i_xor(self, ins):
        self._arith(ins, 'xor')

    def i_not(self, ins):
        ty = ins.ty
        a = self.get(ins.srcs[0], ty)
        self.put(ins.dst, self.binop('xor', llty(ty), a, '-1'), ty)

    def i_neg(self, ins):
        ty = ins.ty
        a = self.get(ins.srcs[0], ty)
        t = self.t()
        if isfloat(ty):
            self.w(f'{t} = fneg {llty(ty)} {a}')
        else:
            self.w(f'{t} = sub {llty(ty)} 0, {a}')
        self.put(ins.dst, t, ty)

    def i_mul(self, ins):
        self.need(ins, {'lo', 'hi', 'wide', 'rn'})
        ty = ins.ty
        if isfloat(ty):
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
        else:  # .lo (the default for integer mul requires .lo/.hi/.wide in PTX)
            self.put(ins.dst, self.binop('mul', lt, a, b), ty)

    def i_mad(self, ins):
        self.need(ins, {'lo', 'wide'})
        ty = ins.ty
        if isfloat(ty):
            raise Unsupported(f'line {ins.line}: mad.f32 (use fma)')
        a, b, c = (self.get(s, ty) for s in ins.srcs[:3])
        lt, n = llty(ty), bits(ty)
        if 'wide' in ins.mods:
            ext = 'sext' if issigned(ty) else 'zext'
            wt = f'i{2 * n}'
            m = self.binop('mul', wt, self.cast(ext, lt, a, wt), self.cast(ext, lt, b, wt))
            c = self.get(ins.srcs[2], {16: 'b32', 32: 'b64'}[n])
            self.put(ins.dst, self.binop('add', wt, m, c), {16: 'b32', 32: 'b64'}[n])
        else:
            self.put(ins.dst, self.binop('add', lt, self.binop('mul', lt, a, b), c), ty)

    def i_fma(self, ins):
        self.need(ins, {'rn'})
        ty = ins.ty
        if not isfloat(ty):
            raise Unsupported('fma on integers')
        a, b, c = (self.get(s, ty) for s in ins.srcs[:3])
        suf = 'f32' if bits(ty) == 32 else 'f64'
        self.intr.add(f'declare {llty(ty)} @llvm.fma.{suf}({llty(ty)}, {llty(ty)}, {llty(ty)}) #1')
        t = self.t()
        self.w(f'{t} = call {llty(ty)} @llvm.fma.{suf}({llty(ty)} {a}, {llty(ty)} {b}, {llty(ty)} {c})')
        self.put(ins.dst, t, ty)

    def i_div(self, ins):
        self.need(ins, {'rn'})
        ty = ins.ty
        if isfloat(ty):
            if 'rn' not in ins.mods:
                raise Unsupported(f'line {ins.line}: div.{ty} needs .rn')
            self._arith(ins, None, 'fdiv')
        else:
            self._arith(ins, 'sdiv' if issigned(ty) else 'udiv')

    def i_rem(self, ins):
        self._arith(ins, 'srem' if issigned(ins.ty) else 'urem')

    def _minmax(self, ins, kind):
        ty = ins.ty
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        lt = llty(ty)
        if isfloat(ty):
            # PTX min/max return the non-NaN operand; llvm.minnum/maxnum match.
            nm = {'min': 'minnum', 'max': 'maxnum'}[kind]
            suf = 'f32' if bits(ty) == 32 else 'f64'
            self.intr.add(f'declare {lt} @llvm.{nm}.{suf}({lt}, {lt}) #1')
            t = self.t()
            self.w(f'{t} = call {lt} @llvm.{nm}.{suf}({lt} {a}, {lt} {b})')
        else:
            nm = {'min': ('smin', 'umin'), 'max': ('smax', 'umax')}[kind][0 if issigned(ty) else 1]
            self.intr.add(f'declare {lt} @llvm.{nm}.{lt}({lt}, {lt}) #1')
            t = self.t()
            self.w(f'{t} = call {lt} @llvm.{nm}.{lt}({lt} {a}, {lt} {b})')
        self.put(ins.dst, t, ty)

    def i_min(self, ins):
        self.need(ins, set())
        self._minmax(ins, 'min')

    def i_max(self, ins):
        self.need(ins, set())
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
        if kind == 'shl':
            ov = self.t()
            self.w(f'{ov} = icmp uge {lt} {amt}, {n}')
            sh = self.binop('shl', lt, a, self.binop('and', lt, amt, str(n - 1)))
            r = self.t()
            self.w(f'{r} = select i1 {ov}, {lt} 0, {lt} {sh}')
        elif issigned(ty):
            ov = self.t()
            self.w(f'{ov} = icmp uge {lt} {amt}, {n}')
            amt2 = self.t()
            self.w(f'{amt2} = select i1 {ov}, {lt} {n - 1}, {lt} {amt}')
            r = self.binop('ashr', lt, a, amt2)
        else:
            ov = self.t()
            self.w(f'{ov} = icmp uge {lt} {amt}, {n}')
            sh = self.binop('lshr', lt, a, self.binop('and', lt, amt, str(n - 1)))
            r = self.t()
            self.w(f'{r} = select i1 {ov}, {lt} 0, {lt} {sh}')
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
        self.need(ins, set(self._FCMP) | set(self._ICMP))
        if len(cmpm) != 1:
            raise Unsupported(f'line {ins.line}: setp compare `{ins.text}`')
        c, ty = cmpm[0], ins.ty
        a, b = (self.get(s, ty) for s in ins.srcs[:2])
        t = self.t()
        if isfloat(ty):
            self.w(f'{t} = fcmp {self._FCMP[c]} {llty(ty)} {a}, {b}')
        else:
            p = self._ICMP[c]
            if not issigned(ty) and p in ('slt', 'sle', 'sgt', 'sge'):
                p = 'u' + p[1:]
            self.w(f'{t} = icmp {p} {llty(ty)} {a}, {b}')
        self.put(ins.dst, t, 'pred')

    def i_selp(self, ins):
        ty = ins.ty
        a, b = self.get(ins.srcs[0], ty), self.get(ins.srcs[1], ty)
        p = self.get(ins.srcs[2], 'pred')
        t = self.t()
        self.w(f'{t} = select i1 {p}, {llty(ty)} {a}, {llty(ty)} {b}')
        self.put(ins.dst, t, ty)

    def i_cvt(self, ins):
        tys = [m for m in ins.mods if m in TYPES]
        self.need(ins, {'rn', 'rzi', 'rni', 'sat'})
        if len(tys) != 2:
            raise Unsupported(f'line {ins.line}: cvt `{ins.text}`')
        d, s = tys
        v = self.get(ins.srcs[0], s)
        ld, ls = llty(d), llty(s)
        if isfloat(d) and not isfloat(s):
            r = self.cast('sitofp' if issigned(s) else 'uitofp', ls, v, ld)
        elif isfloat(s) and not isfloat(d):
            if 'rzi' not in ins.mods:
                raise Unsupported(f'line {ins.line}: float->int cvt needs .rzi in this spike')
            nm = 'fptosi.sat' if issigned(d) else 'fptoui.sat'
            self.intr.add(f'declare {ld} @llvm.{nm}.{ld}.{ls}({ls}) #1')
            r = self.t()
            self.w(f'{r} = call {ld} @llvm.{nm}.{ld}.{ls}({ls} {v})')
        elif isfloat(s) and isfloat(d):
            if bits(d) == bits(s):
                r = v
            else:
                r = self.cast('fpext' if bits(d) > bits(s) else 'fptrunc', ls, v, ld)
        else:
            if bits(d) == bits(s):
                r = v
            elif bits(d) > bits(s):
                r = self.cast('sext' if issigned(s) else 'zext', ls, v, ld)
            else:
                r = self.cast('trunc', ls, v, ld)
        self.put(ins.dst, r, d)

    def i_bar(self, ins):
        self.need(ins, {'sync'})
        if 'sync' not in ins.mods or len(ins.srcs) != 1 or not isinstance(ins.srcs[0], Imm) \
                or ins.srcs[0].value != 0:
            raise Unsupported(f'line {ins.line}: only `bar.sync 0` is supported: `{ins.text}`')
        # same lowering clang uses for __syncthreads()
        self.intr.add('declare void @llvm.amdgcn.s.barrier() #2')
        self.w('fence syncscope("workgroup") release')
        self.w('call void @llvm.amdgcn.s.barrier()')
        self.w('fence syncscope("workgroup") acquire')

    # ---- kernel ---------------------------------------------------------
    def emit(self):
        k = self.k
        self.entry_hook = []
        body = []
        for b in k.blocks:
            self.out = []
            for ins in b.instrs:
                self.instr(ins)
            t = b.term
            if t.kind == 'ret':
                self.w('ret void')
            elif t.kind == 'br':
                self.w(f'br label %{self.lab[t.target]}')
            else:
                c = self.get(t.cond, 'pred')
                if t.neg:
                    c = self.binop('xor', 'i1', c, 'true')
                self.w(f'br i1 {c}, label %{self.lab[t.target]}, label %{self.lab[t.fall]}')
            body.append((self.lab[b.label], self.out))
        args = ', '.join(f'{llty(p.ty)} %arg.{p.name}' for p in k.params)
        o = [f'define amdgpu_kernel void @{k.name}({args}) #0 {{', 'entry:']
        for r, ty in k.regs.items():
            lt = llty(ty)
            zero = 'false' if lt == 'i1' else ('0.0' if lt in ('float', 'double') else '0')
            o.append(f'  %{self.slot(Reg(r))} = alloca {lt}, align {max(bits(ty) // 8, 1)}, addrspace(5)')
            o.append(f'  store {lt} {zero}, ptr addrspace(5) %{self.slot(Reg(r))}')
        o += ['  ' + h for h in self.entry_hook]
        o.append(f'  br label %{body[0][0]}')
        for lab, lines in body:
            o.append(f'{lab}:')
            o += lines
        o.append('}')
        return '\n'.join(o)


def emit_module(mod, cpu='gfx1030'):
    intr = set()
    parts = []
    shared = {}
    for s in mod.shared:
        shared[s.name] = s
    for k in mod.kernels:
        for s in k.shared:
            shared[s.name] = s
    glob = [f'@{s.name} = internal addrspace(3) global [{s.size} x i8] poison, align {s.align}'
            for s in shared.values()]
    for k in mod.kernels:
        lower_guards(k)
        parts.append(KernelEmitter(mod, k, intr).emit())
    hdr = ['; generated by ptxtrans (spike-a)',
           'target triple = "amdgcn-amd-amdhsa"', '']
    attrs = ['',
             '; ieee f32 denormals, no fast-math: matches PTX without .ftz',
             'attributes #0 = { nounwind "amdgpu-flat-work-group-size"="1,1024" '
             '"denormal-fp-math"="ieee,ieee" "denormal-fp-math-f32"="ieee,ieee" "uniform-work-group-size"="false" }',
             'attributes #1 = { nounwind nocallback nofree nosync willreturn memory(none) }',
             'attributes #2 = { convergent nounwind nocallback nofree willreturn }']
    return '\n'.join(hdr + glob + [''] + parts + [''] + sorted(intr) + attrs) + '\n'
