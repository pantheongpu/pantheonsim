"""Bit-exact NVIDIA MUFU (SASS multi-function unit) as LLVM IR helper functions for amdgcn.

The model is pantheonsim's (include/vgpu/exec/mufu_model.hpp, tables in mufu_tables.inc, copied here unchanged; Apache-2.0, same
owner): a table of second-degree polynomials fitted to an RTX 3060 over all 2^32 inputs of each instruction; the A10G, T4 and L4 print
the same. This file is a line-by-line port of that header to integer LLVM IR: every function takes the operand's bits (i32) and returns the
result's bits. emit_llvm.py wraps them the way ptxas expands each PTX `.approx` form (docs/numerics/math-functions.md of pantheonsim).
The coefficient tables are `addrspace(4)` constants (global loads on gfx1030).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
K_NAN = 0x7fffffff
OPS = ('rcp', 'rsq', 'sqrt', 'ex2', 'lg2', 'sin', 'cos', 'tanh', 'rcp64h', 'rsq64h')
_TABLES = {'rcp': 'kRcp', 'rsq': 'kRsq', 'sqrt': 'kSqrt', 'ex2': 'kEx2', 'lg2': 'kLg2', 'tanh': 'kTanh', 'sin': 'kSin'}
_DEPS = {'rcp64h': ('rcp',), 'rsq64h': ('rsq',), 'cos': ('sin',), 'h_ex2': ('ex2',), 'h_tanh': ('tanh',)}


def load_tables():
    txt = open(os.path.join(HERE, 'mufu_tables.inc')).read()
    out = {}
    for m in re.finditer(r'inline constexpr Coef (k\w+)\[(\d+)\] = \{(.*?)\n\};', txt, re.S):
        rows = re.findall(r'\{(0x[0-9a-f]+)ull,(-?\d+),(-?\d+)\}', m.group(3))
        assert len(rows) == int(m.group(2)), (m.group(1), len(rows))
        out[m.group(1)] = [(int(a, 16), int(b), int(c)) for a, b, c in rows]
    return out


class _F:
    def __init__(self, name):
        self.name, self.lines, self.n = name, [], 0

    def t(self):
        self.n += 1
        return f'%v{self.n}'

    def op(self, s):
        t = self.t()
        self.lines.append(f'  {t} = {s}')
        return t

    # i32 / i64 helpers; constants are Python ints
    def b(self, o, ty, a, c):
        return self.op(f'{o} {ty} {a}, {c}')

    def cmp(self, p, ty, a, c):
        return self.op(f'icmp {p} {ty} {a}, {c}')

    def sel(self, c, ty, a, b):
        return self.op(f'select i1 {c}, {ty} {a}, {ty} {b}')

    def zext(self, a):
        return self.op(f'zext i32 {a} to i64')

    def sext(self, a):
        return self.op(f'sext i32 {a} to i64')

    def trunc(self, a):
        return self.op(f'trunc i64 {a} to i32')


def _sq19(f, x):
    x64 = f.zext(x)
    sq = f.b('mul', 'i64', x64, x64)
    dropped = '0'
    for i in range(10):
        bit = f.b('and', 'i64', f.b('lshr', 'i64', x64, i), 1)
        dropped = f.b('add', 'i64', dropped, f.b('shl', 'i64', bit, 2 * i))
        if i <= 8:
            v = f.b('and', 'i64', f.b('lshr', 'i64', x64, i + 1), (1 << (17 - 2 * i)) - 1)
            dropped = f.b('add', 'i64', dropped, f.b('shl', 'i64', f.b('mul', 'i64', bit, v), 2 * i + 2))
    return f.trunc(f.b('lshr', 'i64', f.b('sub', 'i64', sq, dropped), 19))


def _poly(f, tab, n, idx, x):
    p = f.op(f'getelementptr [{n} x %xv.coef], ptr addrspace(4) @xv_tab_{tab}, i32 0, i32 {idx}')
    c0 = f.op(f'load i64, ptr addrspace(4) {p}, align 8')
    p1 = f.op(f'getelementptr inbounds i8, ptr addrspace(4) {p}, i32 8')
    c1 = f.op(f'load i32, ptr addrspace(4) {p1}, align 8')
    p2 = f.op(f'getelementptr inbounds i8, ptr addrspace(4) {p}, i32 12')
    c2 = f.op(f'load i32, ptr addrspace(4) {p2}, align 4')
    s = f.zext(_sq19(f, x))
    t1 = f.b('mul', 'i64', f.sext(c1), f.zext(x))
    t2 = f.b('mul', 'i64', f.sext(c2), s)
    return f.b('add', 'i64', f.b('add', 'i64', c0, t1), t2)


def _pack(f, sign, e, p):
    """e: i64 biased exponent, p: i32 24-bit significand"""
    v = f.b('add', 'i64', f.b('shl', 'i64', e, 23), f.b('sub', 'i64', f.zext(p), 0x800000))
    lo = f.cmp('slt', 'i64', v, 0x800000)
    hi = f.cmp('sge', 'i64', v, 0x7f800000)
    nrm = f.b('or', 'i32', sign, f.trunc(v))
    r = f.sel(hi, 'i32', f.b('or', 'i32', sign, 0x7f800000), nrm)
    return f.sel(lo, 'i32', sign, r)


def _from_fixed(f, sign, mag, scale):
    """mag: i64 in units of 2^-scale, cut to 24 significant bits"""
    z = f.cmp('eq', 'i64', mag, 0)
    lz = f.op(f'call i64 @llvm.ctlz.i64(i64 {mag}, i1 false)')
    n = f.b('sub', 'i64', 64, lz)
    big = f.cmp('ugt', 'i64', n, 24)
    m2 = f.sel(big, 'i64', f.b('lshr', 'i64', mag, f.b('sub', 'i64', n, 24)), f.b('shl', 'i64', mag, f.b('sub', 'i64', 24, n)))
    ex = f.b('shl', 'i32', f.trunc(f.b('sub', 'i64', f.b('add', 'i64', n, 127 - 1), scale)), 23)
    r = f.b('or', 'i32', f.b('or', 'i32', sign, ex), f.b('and', 'i32', f.trunc(m2), 0x7fffff))
    return f.sel(z, 'i32', sign, r)


def _fields(f, x):
    sign = f.b('and', 'i32', x, 0x80000000)
    e = f.b('and', 'i32', f.b('lshr', 'i32', x, 23), 0xff)
    m = f.b('and', 'i32', x, 0x7fffff)
    return sign, e, m


def _chain(f, default, *cases):
    """first matching (cond, value) wins: built from the last case back"""
    r = default
    for c, v in reversed(cases):
        r = f.sel(c, 'i32', v, r)
    return r


def _rcp_sig(f, m):
    p = _poly(f, 'rcp', 128, f.b('lshr', 'i32', m, 16), f.b('shl', 'i32', f.b('and', 'i32', m, 0xffff), 1))
    return f.trunc(f.b('ashr', 'i64', p, 17))


def _rsq_sig(f, odd, m):
    idx = f.b('add', 'i32', f.sel(odd, 'i32', 64, 0), f.b('lshr', 'i32', m, 17))
    p = _poly(f, 'rsq', 128, idx, f.b('and', 'i32', m, 0x1ffff))
    r = f.trunc(f.b('ashr', 'i64', p, 17))
    exact = f.b('and', 'i1', f.op(f'xor i1 {odd}, true'), f.cmp('eq', 'i32', m, 0))
    return f.sel(exact, 'i32', 0x1000000, r)


def _gen(name):
    f = _F(name)
    x = '%x'
    if name in ('rcp64h', 'rsq64h'):
        sign = f.b('and', 'i32', x, 0x80000000)
        e = f.b('and', 'i32', f.b('lshr', 'i32', x, 20), 0x7ff)
        m = f.b('and', 'i32', x, 0xfffff)
        m3 = f.b('shl', 'i32', m, 3)
        if name == 'rcp64h':
            sig = f.b('lshr', 'i32', _rcp_sig(f, m3), 3)
            v = f.b('add', 'i64', f.b('shl', 'i64', f.b('sub', 'i64', 2045, f.zext(e)), 20), f.b('sub', 'i64', f.zext(sig), 0x100000))
            norm = _chain(f, f.b('or', 'i32', sign, f.trunc(v)), (f.cmp('slt', 'i64', v, 0x100000), sign))
            r = _chain(f, norm, (f.cmp('eq', 'i32', e, 0x7ff), f.sel(f.cmp('ne', 'i32', m, 0), 'i32', 0x7fffffff, sign)),
                       (f.cmp('eq', 'i32', e, 0), f.b('or', 'i32', sign, 0x7ff00000)))
            # (the chain checks e==0x7ff first: build order is first-wins)
        else:
            u = f.b('sub', 'i32', e, 1023)
            odd = f.cmp('ne', 'i32', f.b('and', 'i32', u, 1), 0)
            sig = f.b('lshr', 'i32', _rsq_sig(f, odd, m3), 3)
            ue = f.b('sub', 'i64', 1022, f.sext(f.b('ashr', 'i32', u, 1)))
            v = f.b('add', 'i64', f.b('shl', 'i64', ue, 20), f.b('sub', 'i64', f.zext(sig), 0x100000))
            norm = f.trunc(v)
            r = _chain(f, norm, (f.cmp('eq', 'i32', e, 0x7ff), f.sel(f.b('or', 'i1', f.cmp('ne', 'i32', m, 0), f.cmp('ne', 'i32', sign, 0)), 'i32', 0x7fffffff, 0)),
                       (f.cmp('eq', 'i32', e, 0), f.b('or', 'i32', sign, 0x7ff00000)), (f.cmp('ne', 'i32', sign, 0), 0x7fffffff))
        return f, r
    sign, e, m = _fields(f, x)
    mnz = f.cmp('ne', 'i32', m, 0)
    sneg = f.cmp('ne', 'i32', sign, 0)
    inf_nan = f.cmp('eq', 'i32', e, 0xff)
    ez = f.cmp('eq', 'i32', e, 0)
    nan = K_NAN
    if name == 'rcp':
        pk = _pack(f, sign, f.b('sub', 'i64', 253, f.zext(e)), _rcp_sig(f, m))
        r = _chain(f, pk, (inf_nan, f.sel(mnz, 'i32', nan, sign)), (ez, f.b('or', 'i32', sign, 0x7f800000)))
    elif name in ('rsq', 'sqrt'):
        u = f.b('sub', 'i32', e, 127)
        odd = f.cmp('ne', 'i32', f.b('and', 'i32', u, 1), 0)
        h = f.sext(f.b('ashr', 'i32', u, 1))
        if name == 'rsq':
            pk = _pack(f, 0, f.b('sub', 'i64', 126, h), _rsq_sig(f, odd, m))
            r = _chain(f, pk, (inf_nan, f.sel(mnz, 'i32', nan, f.sel(sneg, 'i32', nan, 0))), (ez, f.b('or', 'i32', sign, 0x7f800000)), (sneg, nan))
        else:
            idx = f.b('add', 'i32', f.sel(odd, 'i32', 64, 0), f.b('lshr', 'i32', m, 17))
            sig = f.trunc(f.b('ashr', 'i64', _poly(f, 'sqrt', 128, idx, f.b('and', 'i32', m, 0x1ffff)), 17))
            pk = _pack(f, 0, f.b('add', 'i64', 127, h), sig)
            r = _chain(f, pk, (inf_nan, f.sel(mnz, 'i32', nan, f.sel(sneg, 'i32', nan, x))), (ez, sign), (sneg, nan))
    elif name == 'ex2':
        e64 = f.zext(e)
        sig = f.zext(f.b('or', 'i32', m, 0x800000))
        sh = f.b('sub', 'i64', e64, 127)
        left = f.b('shl', 'i64', sig, sh)
        nsh = f.b('sub', 'i64', 127, e64)
        right = f.sel(f.cmp('slt', 'i64', sh, 0), 'i64', 0, 0)
        rsh = f.sel(f.cmp('sgt', 'i64', nsh, 23), 'i64', 0, f.b('lshr', 'i64', sig, nsh))
        t = f.sel(f.cmp('sge', 'i64', sh, 0), 'i64', left, rsh)
        t = f.sel(ez, 'i64', 0, t)
        low = f.cmp('ne', 'i64', f.b('and', 'i64', t, 0x7fffff), 0)
        tn = f.sel(low, 'i64', f.b('xor', 'i64', t, -1), f.b('sub', 'i64', 0, t))
        t = f.sel(f.b('and', 'i1', sneg, f.op(f'xor i1 {ez}, true')), 'i64', tn, t)
        fr = f.b('and', 'i32', f.trunc(t), 0x7fffff)
        p = f.trunc(f.b('ashr', 'i64', _poly(f, 'ex2', 64, f.b('lshr', 'i32', fr, 17), f.b('and', 'i32', fr, 0x1ffff)), 17))
        pk = _pack(f, 0, f.b('add', 'i64', 127, f.b('ashr', 'i64', t, 23)), p)
        big = f.cmp('uge', 'i32', e, 127 + 8)
        r = _chain(f, pk, (inf_nan, f.sel(mnz, 'i32', nan, f.sel(sneg, 'i32', 0, x))), (big, f.sel(sneg, 'i32', 0, 0x7f800000)))
    elif name == 'lg2':
        p = _poly(f, 'lg2', 64, f.b('lshr', 'i32', m, 17), f.b('and', 'i32', m, 0x1ffff))
        v = f.b('add', 'i64', f.b('shl', 'i64', f.sext(f.b('sub', 'i32', e, 127)), 36), f.b('ashr', 'i64', p, 4))
        neg = f.cmp('slt', 'i64', v, 0)
        mag = f.sel(neg, 'i64', f.b('sub', 'i64', f.b('sub', 'i64', 0, v), 1), v)
        res = _from_fixed(f, f.sel(neg, 'i32', 0x80000000, 0), mag, 36)
        one = f.b('and', 'i1', f.cmp('eq', 'i32', e, 127), f.op(f'xor i1 {mnz}, true'))
        r = _chain(f, res, (inf_nan, f.sel(mnz, 'i32', nan, f.sel(sneg, 'i32', nan, x))), (ez, 0xff800000), (sneg, nan), (one, 0))
    elif name in ('sin', 'cos'):
        cos = name == 'cos'
        sig = f.zext(f.b('or', 'i32', m, 0x800000))
        sh = f.b('sub', 'i64', f.zext(e), 125)
        left = f.b('and', 'i64', f.b('shl', 'i64', sig, sh), 0x1ffffff)
        nsh = f.b('sub', 'i64', 125, f.zext(e))
        right = f.sel(f.cmp('sge', 'i64', nsh, 24), 'i64', 0, f.b('lshr', 'i64', sig, nsh))
        ph = f.sel(f.cmp('sge', 'i64', sh, 25), 'i64', 0, f.sel(f.cmp('sge', 'i64', sh, 0), 'i64', left, right))
        ph = f.trunc(f.sel(ez, 'i64', 0, ph))
        if cos:
            ph = f.b('and', 'i32', f.b('add', 'i32', ph, 0x800000), 0x1ffffff)
        q = f.b('lshr', 'i32', ph, 23)
        z = f.b('and', 'i32', ph, 0x7fffff)
        z = f.sel(f.cmp('ne', 'i32', f.b('and', 'i32', q, 1), 0), 'i32', f.b('xor', 'i32', z, 0x7fffff), z)
        s0 = 0 if cos else sign
        s1 = f.sel(f.cmp('ne', 'i32', f.b('and', 'i32', q, 2), 0), 'i32', f.b('xor', 'i32', s0, 0x80000000), s0)
        p = _poly(f, 'sin', 64, f.b('lshr', 'i32', z, 17), f.b('and', 'i32', z, 0x1ffff))
        r = _chain(f, _from_fixed(f, s1, p, 40), (inf_nan, nan))
    elif name == 'tanh':
        k = f.b('sub', 'i32', e, 127 - 8)
        inr = f.b('and', 'i1', f.cmp('uge', 'i32', e, 127 - 8), f.cmp('ult', 'i32', e, 127 + 3))
        kc = f.sel(inr, 'i32', k, 0)
        bp = f.op(f'getelementptr [11 x i32], ptr addrspace(4) @xv_tab_tanhbits, i32 0, i32 {kc}')
        b = f.op(f'load i32, ptr addrspace(4) {bp}, align 4')
        sp = f.op(f'getelementptr [11 x i32], ptr addrspace(4) @xv_tab_tanhbase, i32 0, i32 {kc}')
        base = f.op(f'load i32, ptr addrspace(4) {sp}, align 4')
        idx = f.b('add', 'i32', base, f.b('lshr', 'i32', m, f.b('sub', 'i32', 23, b)))
        xx = f.b('and', 'i32', f.b('lshr', 'i32', m, f.b('sub', 'i32', 6, b)), 0x1ffff)
        res = _from_fixed(f, sign, f.op(f'zext i32 {f.trunc(_poly(f, "tanh", 51, idx, xx))} to i64') if False else _poly(f, 'tanh', 51, idx, xx), 40)
        one = f.b('or', 'i32', sign, 0x3f800000)
        r = _chain(f, res, (inf_nan, f.sel(mnz, 'i32', nan, one)), (f.cmp('ult', 'i32', e, 127 - 8), x), (f.cmp('uge', 'i32', e, 127 + 3), one))
    else:
        raise KeyError(name)
    return f, r


def _gen_half(name):
    """MUFU.<op>.F16: the half widens exactly to a float, the single-precision unit runs, the float is cut toward zero to a half
    (mufu_model.hpp eval_f16). i32 in (low 16 bits), i32 out (upper half zero)."""
    f = _F(name)
    h = f.b('and', 'i32', '%x', 0xffff)
    sign = f.b('shl', 'i32', f.b('and', 'i32', h, 0x8000), 16)
    e = f.b('and', 'i32', f.b('lshr', 'i32', h, 10), 31)
    m = f.b('and', 'i32', h, 0x3ff)
    lz = f.op(f'call i32 @llvm.ctlz.i32(i32 {m}, i1 false)')
    n = f.b('sub', 'i32', 31, lz)
    sub = f.b('or', 'i32', f.b('or', 'i32', sign, f.b('shl', 'i32', f.b('add', 'i32', n, 103), 23)),
              f.b('and', 'i32', f.b('shl', 'i32', m, f.b('sub', 'i32', 23, n)), 0x7fffff))
    nrm = f.b('or', 'i32', f.b('or', 'i32', sign, f.b('shl', 'i32', f.b('add', 'i32', e, 112), 23)), f.b('shl', 'i32', m, 13))
    inf = f.b('or', 'i32', f.b('or', 'i32', sign, 0x7f800000), f.b('shl', 'i32', m, 13))
    fl = _chain(f, sub, (f.cmp('eq', 'i32', e, 31), inf), (f.cmp('ne', 'i32', e, 0), nrm), (f.cmp('eq', 'i32', m, 0), sign))
    u = f.op(f'call i32 @xv_mufu_{name[2:]}(i32 {fl})')
    # f32 -> half, toward zero
    s16 = f.b('and', 'i32', f.b('lshr', 'i32', u, 16), 0x8000)
    ue = f.b('and', 'i32', f.b('lshr', 'i32', u, 23), 0xff)
    um = f.b('and', 'i32', u, 0x7fffff)
    ex = f.b('sub', 'i32', ue, 127)
    nrm2 = f.b('or', 'i32', f.b('or', 'i32', s16, f.b('shl', 'i32', f.b('add', 'i32', ex, 15), 10)), f.b('lshr', 'i32', um, 13))
    sh = f.b('add', 'i32', 13, f.b('sub', 'i32', -14, ex))
    shc = f.sel(f.cmp('slt', 'i32', sh, 24), 'i32', sh, 0)
    subn = f.sel(f.cmp('sge', 'i32', sh, 24), 'i32', s16, f.b('or', 'i32', s16, f.b('lshr', 'i32', f.b('or', 'i32', 0x800000, um), shc)))
    r = _chain(f, subn, (f.cmp('eq', 'i32', ue, 0xff), f.sel(f.cmp('ne', 'i32', um, 0), 'i32', 0x7fff, f.b('or', 'i32', s16, 0x7c00))),
               (f.cmp('sgt', 'i32', ex, 15), f.b('or', 'i32', s16, 0x7c00)), (f.cmp('sge', 'i32', ex, -14), nrm2))
    return f, r


def module_ir(used):
    """LLVM IR text (types, tables, helper functions) for the set of op names in `used`"""
    need = []
    for n in used:
        for d in _DEPS.get(n, ()):
            if d not in used:
                need.append(d)
    ops = sorted(set(used) | set(need))
    tabs = load_tables()
    out = ['%xv.coef = type { i64, i32, i32 }']
    tabnames = set()
    for n in ops:
        if n.startswith('h_'):
            continue
        t = n if n in _TABLES else _DEPS.get(n, (None,))[0]
        if n == 'cos':
            t = 'sin'
        tabnames.add(t)
    for t in sorted(x for x in tabnames if x):
        rows = tabs[_TABLES[t]]
        body = ', '.join(f'%xv.coef {{ i64 {a}, i32 {b}, i32 {c} }}' for a, b, c in rows)
        out.append(f'@xv_tab_{t} = internal addrspace(4) constant [{len(rows)} x %xv.coef] [{body}], align 8')
    if 'tanh' in ops or 'h_tanh' in ops:
        out.append('@xv_tab_tanhbits = internal addrspace(4) constant [11 x i32] [i32 0, i32 0, i32 0, i32 1, i32 1, i32 2, i32 2, i32 2, i32 3, i32 4, i32 3], align 4')
        out.append('@xv_tab_tanhbase = internal addrspace(4) constant [11 x i32] [i32 0, i32 1, i32 2, i32 3, i32 5, i32 7, i32 11, i32 15, i32 19, i32 27, i32 43], align 4')
    out.append('declare i64 @llvm.ctlz.i64(i64, i1 immarg) #1')
    out.append('declare i32 @llvm.ctlz.i32(i32, i1 immarg) #1')
    for n in ops:
        f, r = _gen_half(n) if n.startswith('h_') else _gen(n)
        out.append(f'define internal i32 @xv_mufu_{n}(i32 %x) #3 {{\nentry:')
        out.extend(f.lines)
        out.append(f'  ret i32 {r}\n}}')
    return '\n'.join(out)
