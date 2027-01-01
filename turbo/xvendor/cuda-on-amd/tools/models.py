"""CPU reference models for the xv tests.  model(inputs, spec) -> {out name: bytes}.
inputs: {buffer name: bytes of the initial contents (as dumped by the runner)}.  Integer arithmetic only
unless the float result is order/contraction independent."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from xvlib import unpack, pack, f32

M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF


def s32(x):
    x &= M32
    return x - (1 << 32) if x >> 31 else x


def vadd(inp, spec):
    a, b = unpack('f32', inp['a']), unpack('f32', inp['b'])
    return {'c': pack('f32', [f32(x + y) for x, y in zip(a, b)])}


def atom_int(inp, spec):
    v = unpack('u32', inp['in'])
    n = len(v)
    acc = unpack('u32', inp['acc'])
    sacc = unpack('i32', inp['sacc'])
    acc[0] = sum(v) & M32
    acc[1] = min(acc[1], min(v))
    acc[2] = max(acc[2], max(v))
    t = acc[3]
    for x in v:
        t &= (x | 0xF0F0F0F0)
    acc[3] = t
    t = 0
    for x in v:
        t |= x
    acc[4] = t
    t = 0
    for x in v:
        t ^= x
    acc[5] = t
    acc[6] = n % 8                      # inc wraps to 0 after 7
    d = acc[7]
    for _ in range(n):
        d = 9 if (d == 0 or d > 9) else d - 1
    acc[7] = d
    acc[10] = sum(v) & M32
    sacc[0] = s32(sum(x - 50000 for x in v))
    sacc[1] = min(sacc[1], min(x - 50000 for x in v))
    sacc[2] = max(sacc[2], max(x - 50000 for x in v))
    hist = [0] * 64
    for x in v:
        hist[x & 63] += 1
    return {'acc': pack('u32', acc), 'sacc': pack('i32', [s32(x) for x in sacc]), 'hist': pack('u32', hist)}


def atom_exch(inp, spec):
    return {}


def inv_atom_exch(out, inp):
    v = unpack('u32', inp['in'])
    slot, so = unpack('u32', out['slot'])[0], unpack('u32', out['sumold'])[0]
    ok = ((slot + so) & M32) == (sum(v) & M32) and slot in v
    return ok, f'slot+sum(old) = {(slot + so) & M32}, expected {sum(v) & M32}; slot in input set: {slot in v}'


def atom_wide(inp, spec):
    v = [x & 1023 for x in unpack('u32', inp['in'])]
    a64 = unpack('u64', inp['a64'])
    a64[0] = sum(x * 4294967311 for x in v) & M64
    a64[1] = max(x << 20 for x in v)
    a64[2] = min(a64[2], min(x + 7 for x in v))
    t = 0
    for x in v:
        t |= 1 << (x & 63)
    a64[3] = t
    return {'a64': pack('u64', a64), 'af': pack('f32', [f32(float(sum(v))), f32(0.5 * len(v)), 0.0, 0.0]),
            'ad': pack('f64', [2.0 * sum(v), 0.0, 0.0, 0.0])}


def inv_atom_wide(out, inp):
    v = [x & 1023 for x in unpack('u32', inp['in'])]
    aex = unpack('f32', out['aex'])
    ok = aex[0] + aex[1] == float(sum(v))
    return ok, f'aex[0]+aex[1] = {aex[0] + aex[1]}, expected {float(sum(v))}'


def vec_ldst(inp, spec):
    n = 4096
    in4, in2, ini4 = unpack('f32', inp['in4']), unpack('i32', inp['in2']), unpack('i32', inp['ini4'])
    out4, out2, outi4 = [float('nan')] * len(in4), [0] * len(in2), [0] * len(ini4)
    import struct
    out4 = list(struct.unpack('<%df' % len(in4), b'\xcd' * (4 * len(in4))))
    out2 = list(struct.unpack('<%di' % len(in2), b'\xcd' * (4 * len(in2))))
    outi4 = list(struct.unpack('<%di' % len(ini4), b'\xcd' * (4 * len(ini4))))
    for i in range(n):
        v = in4[4 * i:4 * i + 4]
        # out4[i] = s[(tid+1)&255] where s[t] = reversed in4[blockbase + t]; blocks of 256, grid 16 -> all i < n
        t = i % 256
        base = i - t
        src = base + ((t + 1) & 255)
        w = in4[4 * src:4 * src + 4]
        out4[4 * i:4 * i + 4] = [w[3], w[2], w[1], w[0]]
        out2[2 * i:2 * i + 2] = [in2[2 * i + 1], s32(in2[2 * i] + 1)]
        q = ini4[4 * i:4 * i + 4]
        outi4[4 * i:4 * i + 4] = [q[2], q[3], q[0], q[1]]
    return {'out4': pack('f32', out4), 'out2': pack('i32', out2), 'outi4': pack('i32', outi4)}


def local_arr(inp, spec):
    idx = unpack('i32', inp['idx'])
    out = []
    for i in range(len(idx)):
        t = i % 128
        a = [k * 3 + t for k in range(32)]
        j = idx[i] & 31
        s = 0
        for k in range(8):
            a[(j + k) & 31] += k
            s += a[(j * 3 + k) & 31]
        out.append(s32(s))
    return {'out': pack('i32', out)}


def call_fn(inp, spec):
    a = unpack('i32', inp['a'])
    oi, ow = [], []
    for i, x in enumerate(a):
        r = x
        for k in range(4):
            r = s32(r * 31 + i + k)
        oi.append(r)
        ow.append(((x & M32) << 32) | i)
    return {'oi': pack('i32', oi), 'ow': pack('u64', ow)}


def const_mem(inp, spec):
    n = 2048
    idx = unpack('i32', inp['idx'])
    tab = unpack('f32', inp['sym_c_tab'])
    return {'o1': pack('f32', [f32(tab[x & 15] * 2.0) for x in idx]), 'o2': pack('i32', [[10, 20, 30, 40][i & 3] + [1000, 2000, 3000, 4000][(i >> 2) & 3] for i in range(n)]),
            'sym_d_counter': pack('i32', [n])}


def generic_ptr(inp, spec):
    g = unpack('f32', inp['g'])
    out = []
    for x in g:
        p = f32(f32(x * 2.0) + 1.0)
        # r = bump(shared) = p ; r2 = bump(global) = p ; out = r + r2*0.5  (fma or not: r2*0.5 is exact)
        out.append(f32(p + f32(p * 0.5)))
    return {'out': pack('f32', out)}


def dyn_small(inp, spec):
    b8, s16, u16 = unpack('u8', inp['b8']), unpack('i16', inp['s16']), unpack('u16', inp['u16'])
    n = len(b8)
    ob8, os16, o32 = [], [], []
    for i in range(n):
        t = i % 128
        base = i - t
        left = (b8[base + (t + 1) % 128] + 1) & 255
        ob8.append(left)
        v = (s16[i] * 3 - 1)
        os16.append(((v + 32768) & 0xFFFF) - 32768)
        sb = b8[i] - 256 if b8[i] > 127 else b8[i]
        o32.append((sb + u16[i] + s16[i]) & M32)
    return {'ob8': pack('u8', ob8), 'os16': pack('i16', os16), 'o32': pack('u32', o32)}


def local_big(inp, spec):
    idx = unpack('i32', inp['idx'])
    out = []
    for i in range(len(idx)):
        a = [s32(k * 7 + i) for k in range(300)]
        j = idx[i]
        s = 0
        for k in range(16):
            a[(j + k * 13) % 300] ^= k
            s += a[(j * 5 + k) % 300]
        out.append(s32(s))
    return {'out': pack('i32', out)}


MODELS = {'local_big': local_big, 'vadd': vadd, 'atom_int': atom_int, 'atom_wide': atom_wide, 'vec_ldst': vec_ldst, 'local_arr': local_arr,
          'call_fn': call_fn, 'const_mem': const_mem, 'generic_ptr': generic_ptr, 'dyn_small': dyn_small}
INVARIANTS = {'atom_exch': inv_atom_exch, 'atom_wide': inv_atom_wide}
