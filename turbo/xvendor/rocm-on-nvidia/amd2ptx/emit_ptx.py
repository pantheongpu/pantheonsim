"""IR -> PTX (sm_86, one thread = one wave32 lane, one warp = one wave).  See DESIGN.md."""
import re
from .ir import V, P, K, Op, Term, Kernel

class EmitError(Exception): pass

ARCH_VARS = re.compile(r'^(s\d+|v\d+|vcc|exec|m0)$')

class PtxEmitter:
    def __init__(self, k: Kernel, ptx_version="8.7", target="sm_86", check_uniform=False):
        self.k, self.ver, self.target = k, ptx_version, target
        self.check_uniform = check_uniform
        self.lines = []
        self.nq = 0; self.nd = 0; self.nx = 0; self.nh = 0
        self.ftz = '.ftz' if k.ftz else ''
        self.pred_temps = set()
        self.vars = set()

    # ---- register bookkeeping -----------------------------------------------------------
    def scan(self):
        for b in self.k.blocks:
            for o in b.ops:
                for i, d in enumerate(o.dst):
                    if o.opc in ('cmp', 'testbit', 'fclass') or (o.opc == 'addc' and i == 1):
                        if isinstance(d, V) and d.temp: self.pred_temps.add(d.name)
                for x in list(o.dst) + list(o.src):
                    for v in ([x.lo, x.hi] if isinstance(x, P) else [x] if isinstance(x, V) else []):
                        self.vars.add(v.name)

    def ldsname(self): return f"lds_{self.k.name}" if self.k.dyn_lds else "lds"
    def q(self):  self.nq += 1; return f"%q{self.nq}"       # scratch predicate
    def d(self):  self.nd += 1; return f"%d{self.nd}"       # scratch b64
    def x(self):  self.nx += 1; return f"%x{self.nx}"       # scratch b32
    def h(self):  self.nh += 1; return f"%h{self.nh}"       # scratch b16
    def w(self, s): self.lines.append("\t" + s)

    # ---- operands ----------------------------------------------------------------------
    def r(self, x, ty='b32'):
        """Render a 32-bit source operand (immediates in the type's literal form)."""
        if isinstance(x, V): return '%' + x.name
        if isinstance(x, K):
            if ty.startswith('f'): return "0f%08X" % (x.val & 0xffffffff)
            return str(x.val & 0xffffffff) if ty[0] in 'ub' else str(((x.val & 0xffffffff) ^ 0x80000000) - 0x80000000)
        raise EmitError(f"bad 32-bit operand {x!r}")

    def r64(self, x):
        """64-bit source -> a b64 register or literal."""
        if isinstance(x, P):
            t = self.d(); self.w(f"mov.b64 {t}, {{%{x.lo.name}, %{x.hi.name}}};"); return t
        if isinstance(x, K): return str(x.val & ((1 << 64) - 1))
        raise EmitError(f"bad 64-bit operand {x!r}")

    def rf64(self, x):
        """64-bit float source: constants as PTX double literals."""
        if isinstance(x, K): return "0d%016X" % (x.val & ((1 << 64) - 1))
        return self.r64(x)

    def mat64(self, x):
        t = self.d(); self.w(f"mov.b64 {t}, {x.val & ((1 << 64) - 1)};"); return t

    def wr64(self, dst: P, src, guard):
        self.w(f"{self.g(guard)}mov.b64 {{%{dst.lo.name}, %{dst.hi.name}}}, {src};")

    def g(self, guard): return "@%pe " if guard else ""

    def update_pe(self):
        self.w("and.b32 %tpe, %exec, %lanebit;")
        self.w("setp.ne.u32 %pe, %tpe, 0;")

    def touch(self, o: Op):
        if any(isinstance(d, V) and d.name == 'exec' for d in o.dst): self.update_pe()

    # ---- main ---------------------------------------------------------------------------
    def emit(self):
        k = self.k; self.scan()
        out = [f"// Lifted from AMDGCN {k.arch} (wave32) by amd2ptx; one thread = one lane, one warp = one wave.",
               f".version {self.ver}", f".target {self.target}", ".address_size 64", ""]
        params = []
        for a in k.args:
            if a.size == 8: params.append(f".param .u64 {k.name}_arg{a.index}")
            elif a.size == 4: params.append(f".param .u32 {k.name}_arg{a.index}")
            else: params.append(f".param .align {8 if a.size >= 8 else 4} .b8 {k.name}_arg{a.index}[{a.size}]")
        self.lines = []
        # --- body
        self.w("mov.u32 %lane, %laneid;"); self.w("mov.u32 %one, 1;"); self.w("shl.b32 %lanebit, %one, %lane;")
        if k.lds_bytes or k.dyn_lds: self.w(f"mov.u32 %ldsb, {self.ldsname()};")
        for v in sorted(self.vars):
            if ARCH_VARS.match(v) and v not in ('exec',): self.w(f"mov.b32 %{v}, 0;")
        self.w("setp.ne.u32 %scc, %one, 1;")          # scc = false
        for b in k.blocks:
            self.lines.append(f"L_{b.label}:")
            for o in b.ops: self.op(o)
            self.term(b, k.blocks)
        body = self.lines
        # --- declarations
        decl = ["\t.reg .b32 %lane, %one, %lanebit, %full, %tpe;", "\t.reg .pred %pe, %scc;"]
        regs = sorted(v for v in self.vars if ARCH_VARS.match(v) and v != 'exec')
        decl.append("\t.reg .b32 %exec;")
        for i in range(0, len(regs), 16): decl.append("\t.reg .b32 " + ", ".join('%' + r for r in regs[i:i+16]) + ";")
        temps = sorted(v for v in self.vars if v.startswith('t'))
        tb = [t for t in temps if t not in self.pred_temps]; tp = [t for t in temps if t in self.pred_temps]
        for i in range(0, len(tb), 16): decl.append("\t.reg .b32 " + ", ".join('%' + r for r in tb[i:i+16]) + ";")
        for i in range(0, len(tp), 16): decl.append("\t.reg .pred " + ", ".join('%' + r for r in tp[i:i+16]) + ";")
        if self.nq: decl.append(f"\t.reg .pred %q<{self.nq + 1}>;")
        if self.nd: decl.append(f"\t.reg .b64 %d<{self.nd + 1}>;")
        if self.nx: decl.append(f"\t.reg .b32 %x<{self.nx + 1}>;")
        if self.nh: decl.append(f"\t.reg .b16 %h<{self.nh + 1}>;")
        if k.private_bytes: decl.append(f"\t.local .align 16 .b8 scratch[{(k.private_bytes + 15) // 16 * 16}];")
        if k.lds_bytes or k.dyn_lds:
            decl.append(f"\t.reg .b32 %ldsb;")
            if not k.dyn_lds: decl.append(f"\t.shared .align 16 .b8 lds[{k.lds_bytes}];")
        if k.dyn_lds:
            out.append(f"// AMD2PTX-DYNLDS {k.name} {k.lds_bytes}")
            out.append(f".extern .shared .align 16 .b8 {self.ldsname()}[];")
        out.append(f".visible .entry {k.name}(" + ("\n    " + ",\n    ".join(params) + "\n" if params else "") + ")")
        out.append("{"); out += decl; out += body; out.append("}")
        return "\n".join(out) + "\n"

    # ---- ops ----------------------------------------------------------------------------
    BIN32 = {'add': 'add.u32', 'sub': 'sub.u32', 'mul': 'mul.lo.u32', 'and': 'and.b32', 'or': 'or.b32', 'xor': 'xor.b32'}
    def op(self, o: Op):
        m = getattr(self, 'o_' + o.opc.replace('.', '_'), None)
        if m is None: raise EmitError(f"no PTX lowering for IR op {o.opc}")
        self.w(f"// {o.opc}.{o.ty} {', '.join(map(str, o.dst))} <- {', '.join(map(str, o.src))}"
               + (f"   [amd pc {o.src_pc:#x}]" if o.src_pc >= 0 else "") + (" @exec" if o.guard else ""))
        m(o); self.touch(o)

    def o_note(self, o): self.w(f"// {o.attrs['text']}   (scheduling hint, not translated)")
    def o_bar(self, o): self.w("bar.sync 0;")
    def o_exec_init(self, o):
        self.w("activemask.b32 %exec;"); self.w("mov.b32 %full, %exec;")
    def o_sysval(self, o):
        if o.attrs['name'] == 'dyn_lds_size':              # hidden_dynamic_lds_size = launch shared bytes minus the static part
            self.w(f"mov.u32 {self.r(o.dst[0])}, %dynamic_smem_size;")
            if self.k.lds_bytes: self.w(f"sub.u32 {self.r(o.dst[0])}, {self.r(o.dst[0])}, {self.k.lds_bytes};")
            return
        self.w(f"mov.u32 {self.r(o.dst[0])}, %{o.attrs['name']};")
    def o_param(self, o):
        a = o.attrs; nm = f"{self.k.name}_arg{a['arg']}"
        if a.get('mode') == 'byte':
            self.w(f"ld.param.u8 {self.r(o.dst[0])}, [{nm}+{a['byteoff']}];"); return
        if a['size'] == 4: self.w(f"ld.param.u32 {self.r(o.dst[0])}, [{nm}];")
        else:
            t = self.d(); self.w(f"ld.param.u64 {t}, [{nm}];")
            lo, hi = self.x(), self.x()
            self.w(f"mov.b64 {{{lo}, {hi}}}, {t};")
            self.w(f"mov.b32 {self.r(o.dst[0])}, {hi if a['part'] else lo};")
    def o_mov(self, o):
        d, s = o.dst[0], o.src[0]
        if o.ty == 'b64':
            if isinstance(d, P): self.wr64(d, self.r64(s), o.guard)
            else: raise EmitError("mov b64 to non-pair")
        else: self.w(f"{self.g(o.guard)}mov.b32 {self.r(d)}, {self.r(s)};")

    def shamt(self, b, mask):
        if isinstance(b, K): return str(b.val & mask)
        t = self.q_t32(); self.w(f"and.b32 {t}, {self.r(b)}, {mask};"); return t
    def q_t32(self): return self.x()

    def o_bin(self, o):
        op = o.attrs['op']; d = o.dst[0]; a, b = o.src; ty = o.ty
        if ty == 'f64':
            ins = {'add': 'add.rn', 'sub': 'sub.rn', 'mul': 'mul.rn', 'min': 'min', 'max': 'max', 'div': 'div.rn'}[op]
            t = self.d(); self.w(f"{ins}.f64 {t}, {self.rf64(a)}, {self.rf64(b)};"); self.wr64(d, t, o.guard); return
        if ty == 'b64':
            ra = self.r64(a); t = self.d()
            if op in ('shl', 'shr', 'sar'):
                sh = self.shamt(b, 63)
                ins = {'shl': 'shl.b64', 'shr': 'shr.u64', 'sar': 'shr.s64'}[op]
                self.w(f"{ins} {t}, {ra}, {sh};")
            elif op in ('and', 'or', 'xor'):
                self.w(f"{op}.b64 {t}, {ra}, {self.r64(b)};")
            else: raise EmitError(f"64-bit {op}")
            self.wr64(d, t, o.guard); return
        g = self.g(o.guard); dd = self.r(d)
        if ty == 'f32':
            ins = {'add': 'add.rn', 'sub': 'sub.rn', 'mul': 'mul.rn', 'min': 'min', 'max': 'max', 'div': 'div.rn'}[op]
            self.w(f"{g}{ins}{self.ftz}.f32 {dd}, {self.r(a, 'f32')}, {self.r(b, 'f32')};"); return
        if op in ('shl', 'shr', 'sar'):
            sh = self.shamt(b, 31)
            ins = {'shl': 'shl.b32', 'shr': 'shr.u32', 'sar': 'shr.s32'}[op]
            self.w(f"{g}{ins} {dd}, {self.r(a)}, {sh};"); return
        if op in ('andn', 'orn'):
            t = self.q_t32(); self.w(f"not.b32 {t}, {self.r(b)};")
            self.w(f"{g}{'and' if op == 'andn' else 'or'}.b32 {dd}, {self.r(a)}, {t};"); return
        if op == 'div':
            pass
        if op in ('min', 'max'):
            self.w(f"{g}{op}.{ty} {dd}, {self.r(a, ty)}, {self.r(b, ty)};"); return
        if op not in self.BIN32: raise EmitError(f"32-bit op {op}")
        ins = self.BIN32[op]
        if ty == 's32' and op == 'sub': ins = 'sub.s32'
        self.w(f"{g}{ins} {dd}, {self.r(a)}, {self.r(b)};")

    UN = {'neg': 'neg.f32', 'abs': 'abs.f32', 'floor': 'cvt.rmi.f32.f32', 'ceil': 'cvt.rpi.f32.f32', 'trunc': 'cvt.rzi.f32.f32',
          'rndne': 'cvt.rni.f32.f32', 'rcp': 'rcp.rn.f32', 'sqrt': 'sqrt.rn.f32', 'rsq': 'rsqrt.approx.f32', 'exp': 'ex2.approx.f32',
          'log': 'lg2.approx.f32'}
    def o_un(self, o):
        if o.ty == 'f64':
            ins = {'neg': 'neg.f64', 'abs': 'abs.f64', 'floor': 'cvt.rmi.f64.f64', 'ceil': 'cvt.rpi.f64.f64', 'trunc': 'cvt.rzi.f64.f64',
                   'rndne': 'cvt.rni.f64.f64', 'rcp': 'rcp.rn.f64', 'sqrt': 'sqrt.rn.f64', 'rsq': 'rsqrt.approx.f64'}[o.attrs['op']]
            t = self.d(); self.w(f"{ins} {t}, {self.rf64(o.src[0])};"); self.wr64(o.dst[0], t, o.guard); return
        if o.attrs['op'] in ('frexp_mant', 'frexp_exp'): self.frexp(o); return
        op = o.attrs['op']; g = self.g(o.guard); d = self.r(o.dst[0]); a = self.r(o.src[0], 'f32') if not isinstance(o.src[0], K) else self.mat(o.src[0])
        if op in ('sin', 'cos'): self.sincos_rev(op, a, d, g); return
        if op == 'log': self.log2_acc(a, d, g); return
        if op == 'fract':
            t = self.x(); self.w(f"cvt.rmi.f32.f32 {t}, {a};"); self.w(f"{g}sub.rn.f32 {d}, {a}, {t};"); return
        self.w(f"{g}{self.UN[op]} {d}, {a};")
    def o_cvt64(self, o):
        m = o.attrs['mode']; g = self.g(o.guard)
        src = o.src[0]
        if m == 'f2d':
            a = self.mat(src) if isinstance(src, K) else self.r(src); t = self.d(); self.w(f"cvt.f64.f32 {t}, {a};"); self.wr64(o.dst[0], t, o.guard)
        elif m in ('i2d', 'u2d'):
            a = self.mat(src) if isinstance(src, K) else self.r(src); t = self.d(); self.w(f"cvt.rn.f64.{'s32' if m == 'i2d' else 'u32'} {t}, {a};"); self.wr64(o.dst[0], t, o.guard)
        elif m == 'd2f': self.w(f"{g}cvt.rn.f32.f64 {self.r(o.dst[0])}, {self.rf64(src) if not isinstance(src, K) else self.mat64(src)};")
        else: self.w(f"{g}cvt.rzi.{'s32' if m == 'd2i' else 'u32'}.f64 {self.r(o.dst[0])}, {self.rf64(src) if not isinstance(src, K) else self.mat64(src)};")
    def o_mulhi(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0])
        b = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        self.w(f"{self.g(o.guard)}mul.hi.{o.ty} {self.r(o.dst[0])}, {a}, {b};")
    def o_ldexp64(self, o):
        x = self.r64(o.src[0]); n = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        c = self.x(); self.w(f"max.s32 {c}, {n}, -2300;"); self.w(f"min.s32 {c}, {c}, 2300;")
        a = self.x(); self.w(f"div.s32 {a}, {c}, 3;"); b = self.x(); self.w(f"sub.s32 {b}, {c}, {a};")
        b2 = self.x(); self.w(f"shr.s32 {b2}, {b}, 1;"); c2 = self.x(); self.w(f"sub.s32 {c2}, {b}, {b2};")
        r = self.d(); self.w(f"mov.b64 {r}, {x};")
        for ex in (a, b2, c2):
            p = self.x(); self.w(f"add.s32 {p}, {ex}, 1023;"); self.w(f"shl.b32 {p}, {p}, 20;")
            pd = self.d(); self.w(f"mov.b64 {pd}, {{0, {p}}};"); self.w(f"mul.rn.f64 {r}, {r}, {pd};")
        self.wr64(o.dst[0], r, o.guard)
    def fh(self, v):
        import struct
        return "0f%08X" % struct.unpack('<I', struct.pack('<f', v))[0]
    def sincos_rev(self, op, a, d, g):
        """sin/cos of 2*pi*x (AMD v_sin_f32/v_cos_f32 take revolutions): exact reduction r = x - rint(x), symmetry fold to
        |theta| <= pi/2, Taylor polynomial in theta^2.  PTX sin.approx has ~2^-21 *absolute* error, i.e. hundreds of ulp near zero crossings."""
        r, q, th, u, p, sg = self.x(), self.x(), self.x(), self.x(), self.x(), self.x(); pa, pb = self.q(), self.q()
        self.w(f"cvt.rni.f32.f32 {q}, {a};"); self.w(f"sub.rn.f32 {r}, {a}, {q};")                      # r in [-0.5, 0.5]
        if op == 'sin':
            ab = self.x(); self.w(f"abs.f32 {ab}, {r};"); self.w(f"setp.gt.f32 {pa}, {ab}, 0f3E800000;")   # |r| > 0.25
            self.w(f"copysign.f32 {sg}, {r}, 0f3F000000;")                                              # sign(r) * 0.5
            self.w(f"sub.rn.f32 {th}, {sg}, {r};"); self.w(f"selp.f32 {th}, {th}, {r}, {pa};")
            self.w(f"mul.rn.f32 {th}, {th}, 0f40C90FDB;"); self.w(f"mul.rn.f32 {u}, {th}, {th};")        # theta = 2*pi*s
            co = [1.0 / 6227020800.0, -1.0 / 39916800.0, 1.0 / 362880.0, -1.0 / 5040.0, 1.0 / 120.0, -1.0 / 6.0, 1.0]
            self.w(f"mov.b32 {p}, {self.fh(co[0])};")
            for c in co[1:]: self.w(f"fma.rn.f32 {p}, {p}, {u}, {self.fh(c)};")
            self.w(f"{g}mul.rn.f32 {d}, {p}, {th};")
        else:
            ab = self.x(); self.w(f"abs.f32 {ab}, {r};"); self.w(f"setp.gt.f32 {pa}, {ab}, 0f3E800000;")
            self.w(f"sub.rn.f32 {th}, 0f3F000000, {ab};"); self.w(f"selp.f32 {th}, {th}, {ab}, {pa};")
            self.w(f"mul.rn.f32 {th}, {th}, 0f40C90FDB;"); self.w(f"mul.rn.f32 {u}, {th}, {th};")
            co = [1.0 / 479001600.0, -1.0 / 3628800.0, 1.0 / 40320.0, -1.0 / 720.0, 1.0 / 24.0, -1.0 / 2.0, 1.0]
            self.w(f"mov.b32 {p}, {self.fh(co[0])};")
            for c in co[1:]: self.w(f"fma.rn.f32 {p}, {p}, {u}, {self.fh(c)};")
            self.w(f"neg.f32 {sg}, {p};"); self.w(f"selp.f32 {p}, {sg}, {p}, {pa};"); self.w(f"{g}mov.b32 {d}, {p};")
    def log2_acc(self, a, d, g):
        """log2(x) accurate to a few ulp (PTX lg2.approx has ~2^-22 absolute error: tens of ulp near x = 1)."""
        bits, ab, ex, m, t, f, s, p, res = [self.x() for _ in range(9)]; q1, q2, q3, q4 = [self.q() for _ in range(4)]
        self.w(f"mov.b32 {bits}, {a};"); self.w(f"and.b32 {ab}, {bits}, 2147483647;")
        # denormal input: scale by 2^24 and remember
        sc = self.x(); self.w(f"setp.lt.u32 {q1}, {ab}, 8388608;"); self.w(f"setp.ne.u32 {q2}, {ab}, 0;"); self.w(f"and.pred {q1}, {q1}, {q2};")
        self.w(f"mul.rn.f32 {sc}, {a}, 0f4B800000;"); self.w(f"selp.b32 {bits}, {sc}, {bits}, {q1};")
        adj = self.x(); self.w(f"selp.s32 {adj}, -24, 0, {q1};")
        self.w(f"shr.u32 {ex}, {bits}, 23;"); self.w(f"and.b32 {ex}, {ex}, 255;"); self.w(f"sub.s32 {ex}, {ex}, 127;")
        self.w(f"and.b32 {m}, {bits}, 8388607;"); self.w(f"or.b32 {m}, {m}, 1065353216;")              # m in [1,2)
        self.w(f"setp.gt.f32 {q3}, {m}, 0f3FB504F3;")                                                  # m > sqrt(2): m/2, e+1
        self.w(f"mul.rn.f32 {t}, {m}, 0f3F000000;"); self.w(f"selp.f32 {m}, {t}, {m}, {q3};")
        self.w(f"selp.s32 {t}, 1, 0, {q3};"); self.w(f"add.s32 {ex}, {ex}, {t};"); self.w(f"add.s32 {ex}, {ex}, {adj};")
        self.w(f"sub.rn.f32 {f}, {m}, 0f3F800000;"); self.w(f"add.rn.f32 {s}, {f}, 0f40000000;"); self.w(f"div.rn.f32 {t}, {f}, {s};")   # t = f/(2+f)
        self.w(f"mul.rn.f32 {s}, {t}, {t};")
        co = [1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0]
        self.w(f"mov.b32 {p}, {self.fh(co[0])};")
        for c in co[1:]: self.w(f"fma.rn.f32 {p}, {p}, {s}, {self.fh(c)};")
        self.w(f"mul.rn.f32 {p}, {p}, {t};")                                                            # atanh series: ln(1+f)/2
        self.w(f"mul.rn.f32 {p}, {p}, 0f40000000;"); self.w(f"mul.rn.f32 {p}, {p}, 0f3FB8AA3B;")        # * 2 * log2(e)
        self.w(f"cvt.rn.f32.s32 {res}, {ex};"); self.w(f"add.rn.f32 {res}, {res}, {p};")
        # specials: +-0 -> -inf ; negative or -inf -> NaN ; +inf/NaN pass through
        self.w(f"setp.eq.u32 {q1}, {ab}, 0;"); self.w(f"selp.b32 {res}, 4286578688, {res}, {q1};")
        self.w(f"setp.ne.u32 {q2}, {ab}, 0;"); self.w(f"shr.u32 {t}, {bits}, 31;")                       # note: bits was possibly rescaled; sign unaffected
        orig = self.x(); self.w(f"mov.b32 {orig}, {a};"); self.w(f"setp.lt.s32 {q3}, {orig}, 0;"); self.w(f"and.pred {q3}, {q3}, {q2};"); self.w(f"selp.b32 {res}, 2143289344, {res}, {q3};")
        self.w(f"and.b32 {ab}, {orig}, 2147483647;"); self.w(f"setp.ge.u32 {q4}, {ab}, 2139095040;"); self.w(f"setp.ge.s32 {q3}, {orig}, 0;"); self.w(f"and.pred {q4}, {q4}, {q3};")
        self.w(f"selp.b32 {res}, {orig}, {res}, {q4};")
        self.w(f"setp.gt.u32 {q4}, {ab}, 2139095040;"); self.w(f"selp.b32 {res}, 2143289344, {res}, {q4};")   # NaN with sign bit -> qNaN
        self.w(f"{g}mov.b32 {d}, {res};")
    def o_shl_sext(self, o):
        t = self.d(); a = self.r(o.src[0]); self.w(f"cvt.s64.s32 {t}, {a};"); self.w(f"shl.b64 {t}, {t}, {o.src[1].val & 63};"); self.wr64(o.dst[0], t, o.guard)
    def o_pred_skip(self, o): self.w(f"@!%pe bra L_{o.attrs['target']};")        # lanes with a clear EXEC bit leave the region (divergent branch)
    def o_warp_sync(self, o): self.w("bar.warp.sync %full;")                      # reconverge before any warp-wide op
    def frexp(self, o):
        """v_frexp_mant_f32 (mantissa in [0.5,1), sign kept; 0/inf/NaN unchanged) and v_frexp_exp_i32_f32 (unbiased exponent + 1; 0 for 0/inf/NaN)."""
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); bits, ab, ex, sc, t = [self.x() for _ in range(5)]; q1, q2, q3 = self.q(), self.q(), self.q()
        self.w(f"mov.b32 {bits}, {a};"); self.w(f"and.b32 {ab}, {bits}, 2147483647;")
        self.w(f"setp.lt.u32 {q1}, {ab}, 8388608;"); self.w(f"setp.ne.u32 {q2}, {ab}, 0;"); self.w(f"and.pred {q1}, {q1}, {q2};")      # denormal
        self.w(f"mul.rn.f32 {sc}, {a}, 0f4B800000;"); self.w(f"selp.b32 {bits}, {sc}, {bits}, {q1};")
        self.w(f"shr.u32 {ex}, {bits}, 23;"); self.w(f"and.b32 {ex}, {ex}, 255;")
        self.w(f"setp.eq.u32 {q3}, {ex}, 255;"); self.w(f"setp.eq.u32 {q2}, {ab}, 0;"); self.w(f"or.pred {q3}, {q3}, {q2};")              # 0, inf, NaN: special
        if o.attrs['op'] == 'frexp_exp':
            self.w(f"sub.s32 {t}, {ex}, 126;"); self.w(f"selp.s32 {sc}, -24, 0, {q1};"); self.w(f"add.s32 {t}, {t}, {sc};"); self.w(f"selp.s32 {t}, 0, {t}, {q3};")
        else:
            self.w(f"and.b32 {t}, {bits}, 2155872255;"); self.w(f"or.b32 {t}, {t}, 1056964608;"); self.w(f"selp.b32 {t}, {a}, {t}, {q3};")   # keep sign+mantissa, exponent -> 126
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_sdwa_dst(self, o):
        """SDWA destination select: put the low bits of the result into BYTE_n / WORD_n of the destination; unused bits padded with 0, sign-extended or preserved."""
        at = o.attrs; sel = at['sel']; un = at['unused']; res = self.r(o.src[0])
        pos, ln = ({0: (0, 8), 1: (8, 8), 2: (16, 8), 3: (24, 8), 4: (0, 16), 5: (16, 16)})[sel]
        t, f = self.x(), self.x()
        self.w(f"bfe.u32 {f}, {res}, 0, {ln};")
        if un == 1:                                                # sign-extend the field to the full dword
            self.w(f"bfe.s32 {t}, {res}, 0, {ln};"); self.w(f"shl.b32 {t}, {t}, {32 - ln - pos if False else 0};")
            if pos: raise EmitError("SDWA sign-extend into a high field")
        elif un == 2:                                              # preserve the other bits
            mask = ((1 << ln) - 1) << pos
            self.w(f"and.b32 {t}, {self.r(o.dst[0])}, {(~mask) & 0xffffffff};"); self.w(f"shl.b32 {f}, {f}, {pos};"); self.w(f"or.b32 {t}, {t}, {f};")
        else:
            self.w(f"shl.b32 {t}, {f}, {pos};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_symaddr(self, o):
        t = self.d(); self.w(f"mov.u64 {t}, {''.join(c if (c.isalnum() or c in '_$') else '_' for c in o.attrs['sym'])};")
        if o.attrs['delta']: self.w(f"add.u64 {t}, {t}, {o.attrs['delta']};")
        self.wr64(o.dst[0], t, False)
    def half_pair(self, x):
        a, b = self.h(), self.h(); self.w(f"mov.b32 {{{a}, {b}}}, {self.r(x)};"); return a, b
    def o_pk16(self, o):
        at = o.attrs; pk = at['pkop']; srcs = [self.half_pair(x) for x in o.src]; res = []
        for lane in (0, 1):
            sel = at['sel'] if lane == 0 else at['sel_hi']; neg = at['neg'] if lane == 0 else at['neg_hi']
            ops = []
            for i, (lo, hi) in enumerate(srcs):
                h = hi if sel[i] else lo
                if neg[i]:
                    t = self.h(); self.w(f"neg.f16 {t}, {h};"); h = t
                ops.append(h)
            d = self.h()
            if pk == 'fma': self.w(f"fma.rn.f16 {d}, {ops[0]}, {ops[1]}, {ops[2]};")
            else: self.w(f"{ {'add': 'add.rn.f16', 'mul': 'mul.rn.f16', 'min': 'min.f16', 'max': 'max.f16'}[pk] } {d}, {ops[0]}, {ops[1]};")
            res.append(d)
        t = self.x(); self.w(f"mov.b32 {t}, {{{res[0]}, {res[1]}}};"); self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_mul24(self, o):
        self.w(f"{self.g(o.guard)}mul24.lo.{o.ty} {self.r(o.dst[0])}, {self.r(o.src[0], o.ty)}, {self.r(o.src[1], o.ty)};")
    def o_bfe(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0])
        self.w(f"{self.g(o.guard)}bfe.{o.ty} {self.r(o.dst[0])}, {a}, {self.r(o.src[1])}, {self.r(o.src[2])};")
    def o_alignbit(self, o):
        a, b, c = [self.mat(x) if isinstance(x, K) else self.r(x) for x in o.src]
        self.w(f"{self.g(o.guard)}shf.r.wrap.b32 {self.r(o.dst[0])}, {b}, {a}, {c};")
    def o_clzm1(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); t = self.x(); q = self.q()
        self.w(f"clz.b32 {t}, {a};"); self.w(f"setp.eq.u32 {q}, {a}, 0;"); self.w(f"selp.b32 {t}, 4294967295, {t}, {q};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_brev(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); self.w(f"brev.b32 {self.r(o.dst[0])}, {a};")
    def o_popc(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); self.w(f"popc.b32 {self.r(o.dst[0])}, {a};")
    def o_ffs(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); t = self.x(); q = self.q()
        self.w(f"brev.b32 {t}, {a};"); self.w(f"clz.b32 {t}, {t};"); self.w(f"setp.eq.u32 {q}, {a}, 0;"); self.w(f"selp.b32 {t}, 4294967295, {t}, {q};")
        self.w(f"mov.b32 {self.r(o.dst[0])}, {t};")
    def o_mbcnt(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); m = self.x(); t = self.x()
        self.w(f"mov.u32 {m}, %lanemask_lt;"); self.w(f"and.b32 {t}, {a}, {m};"); self.w(f"popc.b32 {t}, {t};")
        self.w(f"{self.g(o.guard)}add.u32 {self.r(o.dst[0])}, {t}, {self.r(o.src[1])};")
    def o_madf(self, o):
        t = self.x(); a, b, c = o.src
        self.w(f"mul.rn{self.ftz}.f32 {t}, {self.r(a, 'f32')}, {self.r(b, 'f32')};")
        self.w(f"{self.g(o.guard)}add.rn{self.ftz}.f32 {self.r(o.dst[0])}, {t}, {self.r(c, 'f32')};")
    def o_cvtf2i(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0])
        self.w(f"{self.g(o.guard)}cvt.rzi{'.ftz' if self.ftz else ''}.{o.ty}.f32 {self.r(o.dst[0])}, {a};")
    def o_ldexp(self, o):
        # x * 2^n for any int n: split n into three factors that are each a representable power of two
        x = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); n = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        c = self.x(); self.w(f"max.s32 {c}, {n}, -400;"); self.w(f"min.s32 {c}, {c}, 400;")
        a = self.x(); self.w(f"div.s32 {a}, {c}, 3;"); b = self.x(); self.w(f"sub.s32 {b}, {c}, {a};")
        b2 = self.x(); self.w(f"shr.s32 {b2}, {b}, 1;"); c2 = self.x(); self.w(f"sub.s32 {c2}, {b}, {b2};")
        r = self.x(); self.w(f"mov.b32 {r}, {x};")
        for e in (a, b2, c2):
            p = self.x(); self.w(f"add.s32 {p}, {e}, 127;"); self.w(f"shl.b32 {p}, {p}, 23;")
            self.w(f"mul.rn.f32 {r}, {r}, {p};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {r};")
    def o_readlane(self, o):
        v = self.r(o.src[0]); ln = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1]); t = self.x()
        self.w(f"and.b32 {t}, {ln}, 31;")
        if o.dst[0] is not None: self.w(f"shfl.sync.idx.b32 {self.r(o.dst[0])}, {v}, {t}, 31, %full;")
    def o_readfirstlane(self, o):
        v = self.r(o.src[0]); t = self.x(); q = self.q()
        self.w(f"brev.b32 {t}, %exec;"); self.w(f"clz.b32 {t}, {t};"); self.w(f"setp.eq.u32 {q}, %exec, 0;"); self.w(f"selp.b32 {t}, 0, {t}, {q};")
        if o.dst[0] is not None: self.w(f"shfl.sync.idx.b32 {self.r(o.dst[0])}, {v}, {t}, 31, %full;")
    def o_div_scale(self, o): self.w("// div_scale: consumed by v_div_fixup (division idiom)")
    def o_div_fmas(self, o): self.w("// div_fmas: consumed by v_div_fixup (division idiom)")
    def o_fclass(self, o):
        if o.ty == 'f64': return self.fclass64(o)
        return self.fclass32(o)
    def fclass64(self, o):
        x = self.r64(o.src[0]) if not isinstance(o.src[0], K) else self.mat64(o.src[0]); m = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        lo, hi, e_, mh, sg, idx, c = [self.x() for _ in range(7)]; q, pa, pb, z, p1, p2, p3, p4 = [self.q() for _ in range(8)]
        self.w(f"mov.b64 {{{lo}, {hi}}}, {x};"); self.w(f"shr.u32 {e_}, {hi}, 20;"); self.w(f"and.b32 {e_}, {e_}, 2047;")
        self.w(f"and.b32 {mh}, {hi}, 1048575;"); self.w(f"or.b32 {mh}, {mh}, {lo};")                      # mantissa != 0 ?
        self.w(f"shr.u32 {sg}, {hi}, 31;"); self.w(f"setp.ne.u32 {q}, {sg}, 0;")
        self.w(f"setp.eq.u32 {pa}, {e_}, 2047;"); self.w(f"setp.eq.u32 {pb}, {mh}, 0;"); self.w(f"setp.eq.u32 {z}, {e_}, 0;")
        self.w(f"selp.u32 {idx}, 3, 8, {q};")
        self.w(f"and.pred {p1}, {z}, {pb};"); self.w(f"@{p1} selp.u32 {idx}, 5, 6, {q};")
        self.w(f"not.pred {p2}, {pb};"); self.w(f"and.pred {p2}, {z}, {p2};"); self.w(f"@{p2} selp.u32 {idx}, 4, 7, {q};")
        self.w(f"and.pred {p3}, {pa}, {pb};"); self.w(f"@{p3} selp.u32 {idx}, 2, 9, {q};")
        self.w(f"not.pred {p4}, {pb};"); self.w(f"and.pred {p4}, {pa}, {p4};")
        qn = self.x(); self.w(f"shr.u32 {qn}, {hi}, 19;"); self.w(f"and.b32 {qn}, {qn}, 1;"); self.w(f"@{p4} add.u32 {idx}, {qn}, 0;")
        self.w(f"mov.u32 {c}, 1;"); self.w(f"shl.b32 {c}, {c}, {idx};"); self.w(f"and.b32 {c}, {c}, {m};"); self.w(f"setp.ne.u32 %{o.dst[0].name}, {c}, 0;")
    def o_frexp64(self, o): self.frexp64(o)
    def frexp64(self, o):
        x = self.r64(o.src[0]) if not isinstance(o.src[0], K) else self.mat64(o.src[0]); lo, hi, ex, t, sc = [self.x() for _ in range(5)]
        q1, q2, q3 = self.q(), self.q(), self.q(); xs, xd = self.d(), self.d()
        self.w(f"mov.b64 {{{lo}, {hi}}}, {x};")
        self.w(f"and.b32 {t}, {hi}, 2147483647;"); self.w(f"setp.lt.u32 {q1}, {t}, 1048576;"); self.w(f"or.b32 {sc}, {t}, {lo};"); self.w(f"setp.ne.u32 {q2}, {sc}, 0;"); self.w(f"and.pred {q1}, {q1}, {q2};")   # denormal
        self.w(f"mul.rn.f64 {xs}, {x}, 0d4350000000000000;"); self.w(f"mov.b64 {xd}, {x};"); self.w(f"@{q1} mov.b64 {xd}, {xs};"); self.w(f"mov.b64 {{{lo}, {hi}}}, {xd};")
        self.w(f"shr.u32 {ex}, {hi}, 20;"); self.w(f"and.b32 {ex}, {ex}, 2047;")
        self.w(f"setp.eq.u32 {q3}, {ex}, 2047;"); self.w(f"setp.eq.u32 {q2}, {t}, 0;"); self.w(f"and.b32 {sc}, {t}, {lo};"); self.w(f"setp.eq.u32 {q2}, {t}, 0;")
        zero = self.q(); self.w(f"or.b32 {sc}, {hi}, {lo};"); self.w(f"and.b32 {t}, {hi}, 2147483647;"); self.w(f"or.b32 {t}, {t}, {lo};"); self.w(f"setp.eq.u32 {zero}, {t}, 0;"); self.w(f"or.pred {q3}, {q3}, {zero};")
        if o.attrs['mode'] == 'exp':
            r = self.x(); self.w(f"sub.s32 {r}, {ex}, 1022;"); self.w(f"selp.s32 {sc}, -54, 0, {q1};"); self.w(f"add.s32 {r}, {r}, {sc};"); self.w(f"selp.s32 {r}, 0, {r}, {q3};")
            self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {r};")
        else:
            nh = self.x(); self.w(f"and.b32 {nh}, {hi}, 2148532223;"); self.w(f"or.b32 {nh}, {nh}, 1071644672;"); r = self.d(); self.w(f"mov.b64 {r}, {{{lo}, {nh}}};")
            orig = self.d(); self.w(f"mov.b64 {orig}, {x};"); self.w(f"@{q3} mov.b64 {r}, {orig};"); self.wr64(o.dst[0], r, o.guard)
    def fclass32(self, o):
        x = self.r(o.src[0], 'b32') if not isinstance(o.src[0], K) else self.mat(o.src[0]); m = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        e_, f_, sg, c, t, q = self.x(), self.x(), self.x(), self.x(), self.x(), self.q()
        self.w(f"shr.u32 {e_}, {x}, 23;"); self.w(f"and.b32 {e_}, {e_}, 255;"); self.w(f"and.b32 {f_}, {x}, 8388607;"); self.w(f"shr.u32 {sg}, {x}, 31;")
        # class bit index: nan -> 0/1, inf -> 9/2, normal -> 8/3, denormal -> 7/4, zero -> 6/5
        base = self.x(); self.w(f"mov.u32 {base}, 8;")      # +normal
        def sel(cond_expr, val_pos, val_neg):
            self.w(f"{cond_expr}"); 
        # build with predicated moves
        pa = self.q(); pb = self.q()
        self.w(f"setp.eq.u32 {pa}, {e_}, 255;")           # exp all ones
        self.w(f"setp.eq.u32 {pb}, {f_}, 0;")
        idx = self.x(); self.w(f"mov.u32 {idx}, 8;")
        z = self.q(); self.w(f"setp.eq.u32 {z}, {e_}, 0;")
        # normal:+8/-3 ; denormal +7/-4 ; zero +6/-5 ; inf +9/-2 ; nan +1(q)/0(s) (sign irrelevant)
        n_pos, n_neg = 8, 3
        self.w(f"setp.ne.u32 {q}, {sg}, 0;")
        self.w(f"selp.u32 {idx}, 3, 8, {q};")
        p1 = self.q(); self.w(f"and.pred {p1}, {z}, {pb};"); self.w(f"@{p1} selp.u32 {idx}, 5, 6, {q};")            # zero
        p2 = self.q(); self.w(f"not.pred {p2}, {pb};"); self.w(f"and.pred {p2}, {z}, {p2};"); self.w(f"@{p2} selp.u32 {idx}, 4, 7, {q};")   # denormal
        p3 = self.q(); self.w(f"and.pred {p3}, {pa}, {pb};"); self.w(f"@{p3} selp.u32 {idx}, 2, 9, {q};")          # inf
        p4 = self.q(); self.w(f"not.pred {p4}, {pb};"); self.w(f"and.pred {p4}, {pa}, {p4};")                      # nan
        qn = self.x(); self.w(f"shr.u32 {qn}, {f_}, 22;"); self.w(f"and.b32 {qn}, {qn}, 1;"); self.w(f"@{p4} add.u32 {idx}, {qn}, 0;")   # qnan -> 1, snan -> 0
        self.w(f"mov.u32 {c}, 1;"); self.w(f"shl.b32 {c}, {c}, {idx};"); self.w(f"and.b32 {c}, {c}, {m};")
        self.w(f"setp.ne.u32 %{o.dst[0].name}, {c}, 0;")
    def o_atom_global64(self, o): pass
    def o_atom_global(self, o):
        if o.attrs.get('w64'):
            na = o.attrs['nsrc_addr']; a = self.gaddr(Op('x', src=o.src[:na]), na); data = o.src[na:]; aop = o.attrs['aop']; d = self.d()
            if aop == 'cas': self.w(f"{self.g(o.guard)}atom.global.cas.b64 {d}, [{a}+{o.attrs['off']}], {self.r64(data[1])}, {self.r64(data[0])};")
            else: self.w(f"{self.g(o.guard)}atom.global.{aop}.{o.ty} {d}, [{a}+{o.attrs['off']}], {self.r64(data[0])};")
            if o.dst: self.wr64(o.dst[0], d, o.guard)
            return
        na = o.attrs['nsrc_addr']; sub = Op('x', src=o.src[:na]); a = self.gaddr(sub, na); data = o.src[na:]; aop = o.attrs['aop']
        dst = self.r(o.dst[0]) if o.dst else None
        if dst is None: dst = self.x()
        ty = o.ty
        if aop == 'cas':   # AMD data = {new, compare}; PTX atom.cas d,[a],compare,new
            self.w(f"{self.g(o.guard)}atom.global.cas.b32 {dst}, [{a}+{o.attrs['off']}], {self.r(data[1])}, {self.r(data[0])};")
        else:
            self.w(f"{self.g(o.guard)}atom.global.{aop}.{ty} {dst}, [{a}+{o.attrs['off']}], {self.r(data[0])};")
    def o_atom_lds(self, o):
        t = self.x(); self.w(f"add.u32 {t}, {self.r(o.src[0])}, %ldsb;")
        dst = self.r(o.dst[0]) if o.dst else self.x()
        self.w(f"{self.g(o.guard)}atom.shared.{o.attrs['aop']}.{o.ty} {dst}, [{t}+{o.attrs['off']}], {self.r(o.src[1])};")
    def o_cvt(self, o):
        sty = o.attrs['sty']; src = o.src[0]
        if sty == 'u8':
            t = self.x(); self.w(f"and.b32 {t}, {self.r(src)}, 255;"); src = t; sty = 'u32'
        elif isinstance(src, K): src = self.mat(src)
        else: src = self.r(src)
        self.w(f"{self.g(o.guard)}cvt.rn.f32.{sty} {self.r(o.dst[0])}, {src};")
    def half_in(self, x, hi=False):
        """b16 register holding the low (or high) half of a 32-bit operand."""
        a, b = self.h(), self.h()
        if isinstance(x, K): self.w(f"mov.b32 {{{a}, {b}}}, {x.val & 0xffffffff};")
        else: self.w(f"mov.b32 {{{a}, {b}}}, {self.r(x)};")
        return b if hi else a
    def half_out(self, dst, h, guard):
        """16-bit VALU results go to the low half; the upper half of the destination VGPR is PRESERVED (measured on the RX 6800 with k_hupper)."""
        t, u = self.x(), self.x()
        self.w(f"and.b32 {t}, {self.r(dst)}, 4294901760;"); self.w(f"cvt.u32.u16 {u}, {h};"); self.w(f"or.b32 {t}, {t}, {u};")
        self.w(f"{self.g(guard)}mov.b32 {self.r(dst)}, {t};")
    def o_hbin(self, o):
        a, b = self.half_in(o.src[0]), self.half_in(o.src[1]); d = self.h()
        ins = {'add': 'add.rn.f16', 'sub': 'sub.rn.f16', 'mul': 'mul.rn.f16', 'min': 'min.f16', 'max': 'max.f16'}[o.attrs['op']]
        self.w(f"{ins} {d}, {a}, {b};"); self.half_out(o.dst[0], d, o.guard)
    def o_ibin16(self, o):
        op = o.attrs['op']; a, b = self.half_in(o.src[0]), self.half_in(o.src[1]); d = self.h()
        if op in ('shl', 'shru', 'shrs'):
            n32 = self.x(); self.w(f"cvt.u32.u16 {n32}, {a};"); self.w(f"and.b32 {n32}, {n32}, 15;")     # shift amount is the low 4 bits (first operand after the rev swap)
            ins = {'shl': 'shl.b16', 'shru': 'shr.u16', 'shrs': 'shr.s16'}[op]; self.w(f"{ins} {d}, {b}, {n32};")
        else:
            ins = {'add': 'add.u16', 'sub': 'sub.u16', 'mul': 'mul.lo.u16', 'maxu': 'max.u16', 'minu': 'min.u16', 'maxs': 'max.s16', 'mins': 'min.s16'}[op]
            self.w(f"{ins} {d}, {a}, {b};")
        self.half_out(o.dst[0], d, o.guard)
    def o_hfma(self, o):
        a, b, c = [self.half_in(x) for x in o.src]; d = self.h(); self.w(f"fma.rn.f16 {d}, {a}, {b}, {c};"); self.half_out(o.dst[0], d, o.guard)
    def o_cvt_f2h(self, o):
        d = self.h(); a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0])
        self.w(f"cvt.rn.f16.f32 {d}, {a};"); self.half_out(o.dst[0], d, o.guard)
    def o_cvt_h2f(self, o):
        a = self.half_in(o.src[0]); self.w(f"{self.g(o.guard)}cvt.f32.f16 {self.r(o.dst[0])}, {a};")
    def o_fma_mix(self, o):
        regs = []
        for i, x in enumerate(o.src):
            t = self.x()
            if o.attrs['sel_hi'][i]:
                h = self.half_in(x, hi=bool(o.attrs['sel'][i])); self.w(f"cvt.f32.f16 {t}, {h};")
            else: self.w(f"mov.b32 {t}, {self.mat(x) if isinstance(x, K) else self.r(x)};")
            if o.attrs['absv'][i]: self.w(f"abs.f32 {t}, {t};")
            if o.attrs['neg'][i]: self.w(f"neg.f32 {t}, {t};")
            regs.append(t)
        self.w(f"{self.g(o.guard)}fma.rn{self.ftz}.f32 {self.r(o.dst[0])}, {regs[0]}, {regs[1]}, {regs[2]};")
    def o_fma(self, o):
        if o.ty == 'f64':
            t = self.d(); self.w(f"fma.rn.f64 {t}, {', '.join(self.rf64(x) for x in o.src)};"); self.wr64(o.dst[0], t, o.guard); return
        self.w(f"{self.g(o.guard)}fma.rn{self.ftz}.f32 {self.r(o.dst[0])}, {', '.join(self.r(s, 'f32') for s in o.src)};")
    def o_mad_wide(self, o):
        t = self.d(); a, b, c = o.src
        ra = self.mat(a) if isinstance(a, K) else self.r(a); rb = self.mat(b) if isinstance(b, K) else self.r(b)
        self.w(f"mul.wide.{'s32' if o.ty == 's32' else 'u32'} {t}, {ra}, {rb};")
        self.w(f"add.u64 {t}, {t}, {self.r64(c)};")
        self.wr64(o.dst[0], t, o.guard)
    def o_add64(self, o):
        t = self.d(); self.w(f"add.u64 {t}, {self.r64(o.src[0])}, {self.r64(o.src[1])};")
        self.wr64(o.dst[0], t, o.guard)
    def o_addc(self, o):
        a, b = o.src[0], o.src[1]; cin = o.src[2] if len(o.src) > 2 else None
        t = self.q_t32(); c1 = self.q()
        self.w(f"add.u32 {t}, {self.r(a)}, {self.r(b)};")
        self.w(f"setp.lt.u32 {c1}, {t}, {self.mat(a)};")
        cout = '%' + o.dst[1].name if len(o.dst) > 1 else None
        if cin is not None:
            ci = self.q_t32(); self.w(f"selp.u32 {ci}, 1, 0, {self.r(cin)};")
            t2 = self.q_t32(); c2 = self.q()
            self.w(f"add.u32 {t2}, {t}, {ci};"); self.w(f"setp.lt.u32 {c2}, {t2}, {t};")
            if cout: self.w(f"or.pred {cout}, {c1}, {c2};")
            t = t2
        elif cout: self.w(f"mov.pred {cout}, {c1};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_subb(self, o):
        a, b = o.src[0], o.src[1]; cin = o.src[2] if len(o.src) > 2 else None
        ra = self.mat(a) if isinstance(a, K) else self.r(a); rb = self.mat(b) if isinstance(b, K) else self.r(b)
        t, c1 = self.x(), self.q(); self.w(f"sub.u32 {t}, {ra}, {rb};"); self.w(f"setp.lt.u32 {c1}, {ra}, {rb};")
        cout = '%' + o.dst[1].name if len(o.dst) > 1 else None
        if cin is not None:
            ci, t2, c2 = self.x(), self.x(), self.q(); self.w(f"selp.u32 {ci}, 1, 0, {self.r(cin)};"); self.w(f"sub.u32 {t2}, {t}, {ci};"); self.w(f"setp.lt.u32 {c2}, {t}, {ci};")
            if cout: self.w(f"or.pred {cout}, {c1}, {c2};")
            t = t2
        elif cout: self.w(f"mov.pred {cout}, {c1};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_prmt(self, o):
        a = self.mat(o.src[0]) if isinstance(o.src[0], K) else self.r(o.src[0]); b = self.mat(o.src[1]) if isinstance(o.src[1], K) else self.r(o.src[1])
        self.w(f"{self.g(o.guard)}prmt.b32 {self.r(o.dst[0])}, {a}, {b}, {o.attrs['sel']};")
    def o_d16merge(self, o):
        t = self.x(); v = self.r(o.src[0]); at = o.attrs
        if at['hi']: self.w(f"and.b32 {t}, {self.r(o.dst[0])}, 65535;"); u = self.x(); self.w(f"shl.b32 {u}, {v}, 16;"); self.w(f"or.b32 {t}, {t}, {u};")
        else: self.w(f"and.b32 {t}, {self.r(o.dst[0])}, 4294901760;"); u = self.x(); self.w(f"and.b32 {u}, {v}, 65535;"); self.w(f"or.b32 {t}, {t}, {u};")
        self.w(f"{self.g(o.guard)}mov.b32 {self.r(o.dst[0])}, {t};")
    def o_scalar_add(self, o):
        a, b = o.src; sub = o.attrs['sub']; t = self.q_t32()
        if sub: self.w(f"sub.u32 {t}, {self.r(a)}, {self.r(b)};"); self.w(f"setp.lt.u32 %scc, {self.mat(a)}, {self.r(b)};")
        else:   self.w(f"add.u32 {t}, {self.r(a)}, {self.r(b)};"); self.w(f"setp.lt.u32 %scc, {t}, {self.mat(a)};")
        if o.dst[0] is not None: self.w(f"mov.b32 {self.r(o.dst[0])}, {t};")
    def mat(self, x):
        if isinstance(x, V): return '%' + x.name
        t = self.q_t32(); self.w(f"mov.b32 {t}, {self.r(x)};"); return t
    def o_scalar_addc(self, o):
        a, b = o.src; sub = o.attrs['sub']; t = self.q_t32(); t2 = self.q_t32(); ci = self.q_t32(); c1 = self.q(); c2 = self.q()
        ra = self.mat(a)
        self.w(f"selp.u32 {ci}, 1, 0, %scc;")
        if sub:
            self.w(f"setp.lt.u32 {c1}, {ra}, {self.r(b)};"); self.w(f"sub.u32 {t}, {ra}, {self.r(b)};")
            self.w(f"setp.lt.u32 {c2}, {t}, {ci};"); self.w(f"sub.u32 {t2}, {t}, {ci};")
        else:
            self.w(f"add.u32 {t}, {ra}, {self.r(b)};"); self.w(f"setp.lt.u32 {c1}, {t}, {ra};")
            self.w(f"add.u32 {t2}, {t}, {ci};"); self.w(f"setp.lt.u32 {c2}, {t2}, {t};")
        self.w(f"or.pred %scc, {c1}, {c2};")
        if o.dst[0] is not None: self.w(f"mov.b32 {self.r(o.dst[0])}, {t2};")
    def o_flag(self, o):
        s = o.src[0]
        if o.ty == 'b64': self.w(f"setp.ne.u64 %scc, {self.r64(s)}, 0;")
        else: self.w(f"setp.ne.u32 %scc, {self.r(s)}, 0;")
    CMPOP = {'lt': 'lt', 'le': 'le', 'gt': 'gt', 'ge': 'ge', 'eq': 'eq', 'ne': 'ne', 'geu': 'geu', 'leu': 'leu', 'gtu': 'gtu', 'ltu': 'ltu',
             'neu': 'neu', 'equ': 'equ', 'num': 'num', 'nan': 'nan'}
    def o_cmp(self, o):
        d = o.dst[0]; a, b = o.src; ty = o.ty
        dn = '%' + d.name
        if ty in ('s64', 'u64', 'f64'):
            rr = self.rf64 if ty == 'f64' else self.r64
            self.w(f"setp.{self.CMPOP[o.attrs['cmp']]}.{ty} {dn}, {self.mat64(a) if isinstance(a, K) else rr(a)}, {rr(b)};"); return
        ra = self.mat(a) if isinstance(a, K) else self.r(a, ty)
        self.w(f"setp.{self.CMPOP[o.attrs['cmp']]}.{ty} {dn}, {ra}, {self.r(b, ty)};")
    def o_ballot(self, o):
        p = self.q(); self.w(f"and.pred {p}, %{o.src[0].name}, %pe;")
        if o.dst[0] is None: return
        self.w(f"vote.sync.ballot.b32 {self.r(o.dst[0])}, {p}, %full;")
    def o_testbit(self, o):
        t = self.q_t32(); self.w(f"and.b32 {t}, {self.r(o.src[0])}, %lanebit;")
        self.w(f"setp.ne.u32 %{o.dst[0].name}, {t}, 0;")
    def o_sel(self, o):
        a, b, p = o.src
        self.w(f"{self.g(o.guard)}selp.b32 {self.r(o.dst[0])}, {self.r(b)}, {self.r(a)}, %{p.name};")

    def gaddr(self, o, n_addr):
        """Compute the 64-bit global address (register name) from the address operands."""
        base = o.src[0]
        if isinstance(base, P) and n_addr == 1: return self.r64(base)
        t = self.d(); t2 = self.d()
        self.w(f"cvt.u64.u32 {t2}, {self.r(o.src[1])};")
        self.w(f"add.u64 {t}, {self.r64(base)}, {t2};"); return t
    def o_ld_global(self, o):
        a = self.gaddr(o, len(o.src)); sz = o.attrs['size']; off = o.attrs['off']
        for i, d in enumerate(o.dst):
            ty = o.ty if sz != 4 else 'u32'
            self.w(f"{self.g(o.guard)}ld.global.{ty} {self.r(d)}, [{a}+{off + 4 * i}];")
    def o_st_global(self, o):
        na = o.attrs['nsrc_addr']; sub = Op('x', src=o.src[:na]); a = self.gaddr(sub, na)
        sz = o.attrs['size']; off = o.attrs['off']
        for i, d in enumerate(o.src[na:]):
            self.w(f"{self.g(o.guard)}st.global.u{sz * 8} [{a}+{off + 4 * i}], {self.r(d)};")
    def local_addr(self, o, nsrc_data=0):
        srcs = o.src[:len(o.src) - nsrc_data]; t = self.x(); self.w(f"mov.b32 {t}, 0;")
        for x in srcs: self.w(f"add.u32 {t}, {t}, {self.mat(x) if isinstance(x, K) else self.r(x)};")
        b = self.x(); self.w(f"mov.u32 {b}, scratch;"); self.w(f"add.u32 {t}, {t}, {b};")
        return t
    def o_ld_local(self, o):
        t = self.local_addr(o); self.w(f"{self.g(o.guard)}ld.local.u32 {self.r(o.dst[0])}, [{t}+{o.attrs['off']}];")
    def o_st_local(self, o):
        t = self.local_addr(o, 1); self.w(f"{self.g(o.guard)}st.local.u32 [{t}+{o.attrs['off']}], {self.r(o.src[-1])};")
    def o_ld_lds(self, o):
        t = self.q_t32(); self.w(f"add.u32 {t}, {self.r(o.src[0])}, %ldsb;")
        ty = o.ty if o.ty in ('u8', 's8', 'u16', 's16') else 'u32'
        self.w(f"{self.g(o.guard)}ld.shared.{ty} {self.r(o.dst[0])}, [{t}+{o.attrs['off']}];")
    def o_st_lds(self, o):
        t = self.q_t32(); self.w(f"add.u32 {t}, {self.r(o.src[0])}, %ldsb;")
        ty = o.ty if o.ty in ('u8', 'u16') else 'u32'
        src = self.r(o.src[1])
        if ty != 'u32':
            h = self.h(); self.w(f"cvt.u16.u32 {h}, {src};"); src = h
        self.w(f"{self.g(o.guard)}st.shared.{ty} [{t}+{o.attrs['off']}], {src};")

    def uniform_check(self, pred):
        """Debug switch: every lifted branch must be warp-uniform (the IR's central invariant, which vote.sync and bar.sync rely on).
        A non-uniform condition traps instead of reaching a divergent vote.sync."""
        if not self.check_uniform: return
        am = self.x(); self.w(f"activemask.b32 {am};")                  # uniform among the lanes currently executing (inside raised regions that is a subset)
        u = self.q(); self.w(f"vote.sync.uni.pred {u}, {pred}, {am};"); self.w(f"@!{u} trap;")

    # ---- terminators --------------------------------------------------------------------
    def term(self, b, blocks):
        t = b.term; i = blocks.index(b)
        nxt = blocks[i + 1].label if i + 1 < len(blocks) else None
        if t.kind == 'ret': self.w("ret;"); return
        if t.kind == 'tbr':                       # per-thread loop branch: continue while this lane is active and its exit predicate is false
            q = self.q(); self.w(f"not.pred {q}, %{t.cond};"); self.w(f"and.pred {q}, {q}, %pe;"); self.w(f"@{q} bra L_{t.target};")
            if t.fall != nxt: self.w(f"bra L_{t.fall};")
            return
        if t.kind == 'br':
            if t.target != nxt: self.w(f"bra L_{t.target};")
            return
        c = t.cond; q = self.q()
        if c in ('scc1', 'scc0'):
            self.uniform_check('%scc')
            self.w(f"@%scc bra L_{t.target};" if c == 'scc1' else f"@!%scc bra L_{t.target};")
        else:
            reg = {'vccz': ('%vcc', 'eq'), 'vccnz': ('%vcc', 'ne'), 'execz': ('%exec', 'eq'), 'execnz': ('%exec', 'ne')}[c]
            self.w(f"setp.{reg[1]}.u32 {q}, {reg[0]}, 0;"); self.uniform_check(q); self.w(f"@{q} bra L_{t.target};")
        if t.fall != nxt: self.w(f"bra L_{t.fall};")

def emit_ptx(kernel, **kw):   # kw: ptx_version, target, check_uniform
    e = PtxEmitter(kernel, **kw)
    s = e.emit()
    # scratch .b32 regs (%x<N>) and any helper b32 names drawn from the %d counter
    return s, e
