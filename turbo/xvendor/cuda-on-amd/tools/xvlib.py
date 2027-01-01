"""shared helpers for the xv tools: spec parsing, typed buffer views, float ulp distance"""
import array, struct

CODES = {'f32': 'f', 'f64': 'd', 'i32': 'i', 'u32': 'I', 'i64': 'q', 'u64': 'Q', 'i16': 'h', 'u16': 'H', 'i8': 'b', 'u8': 'B'}


def parse_spec(path):
    d = {'path': path, 'at': {}, 'cmp': {}, 'outs': [], 'bufs': {}, 'syms': {}, 'outsyms': {}, 'raw': []}
    for line in open(path):
        raw = line.rstrip('\n')
        d['raw'].append(raw)
        line = raw.split('#')[0].strip()
        if not line:
            continue
        w = line.split()
        if w[0].startswith('@'):
            k = w[0][1:]
            if k == 'cmp':
                d['cmp'][w[1]] = w[2]
            else:
                d['at'][k] = ' '.join(w[1:])
        elif w[0] == 'kernel':
            d['kernel'] = w[1]
        elif w[0] == 'out':
            d['outs'] += w[1:]
        elif w[0] == 'buf':
            d['bufs'][w[1]] = (w[2], int(w[3]), w[4])
        elif w[0] == 'sym':
            d['syms'][w[1]] = (w[2], int(w[3]), w[4])
        elif w[0] == 'outsym':
            d['outsyms'][w[1]] = (w[2], int(w[3]))
    return d


def unpack(typ, data):
    a = array.array(CODES[typ])
    a.frombytes(data)
    return list(a)


def pack(typ, vals):
    a = array.array(CODES[typ])
    a.extend(vals)
    return a.tobytes()


def f32(x):
    try:
        return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError:
        return float('inf') if x > 0 else float('-inf')


def _key32(b):
    return (0x80000000 - b) if b & 0x80000000 else (b + 0x80000000)


def _key64(b):
    return (0x8000000000000000 - b) if b & 0x8000000000000000 else (b + 0x8000000000000000)


def ulp_diff(typ, x, y):
    """ulp distance between two raw bit patterns; NaN==NaN (any payload) -> 0; NaN vs number -> inf"""
    if typ == 'f32':
        xn = (x & 0x7f800000) == 0x7f800000 and (x & 0x7fffff)
        yn = (y & 0x7f800000) == 0x7f800000 and (y & 0x7fffff)
        if xn or yn:
            return 0 if (xn and yn) else float('inf')
        return abs(_key32(x) - _key32(y))
    xn = (x & 0x7ff0000000000000) == 0x7ff0000000000000 and (x & 0xfffffffffffff)
    yn = (y & 0x7ff0000000000000) == 0x7ff0000000000000 and (y & 0xfffffffffffff)
    if xn or yn:
        return 0 if (xn and yn) else float('inf')
    return abs(_key64(x) - _key64(y))


def compare(typ, a, b, policy):
    """-> (status, detail). status: 'IDENTICAL' | 'EQUIV' (only NaN payload differs, floats) | 'ULP' | 'DIFF'"""
    if a == b:
        return 'IDENTICAL', ''
    if typ in ('f32', 'f64'):
        bits = 'I' if typ == 'f32' else 'Q'
        x, y = unpack('u32' if typ == 'f32' else 'u64', a), unpack('u32' if typ == 'f32' else 'u64', b)
        if len(x) != len(y):
            return 'DIFF', 'length'
        nmis, mx, worst = 0, 0, None
        nan_only = True
        fmt = '<f' if typ == 'f32' else '<d'
        pk = 'I' if typ == 'f32' else 'Q'
        maxabs, maxabs_at = 0.0, None
        for i, (p, q) in enumerate(zip(x, y)):
            if p == q:
                continue
            u = ulp_diff(typ, p, q)
            if u == 0:
                continue
            nan_only = False
            nmis += 1
            if u > mx:
                mx, worst = u, i
            fp_, fq_ = struct.unpack(fmt, struct.pack('<' + pk, p))[0], struct.unpack(fmt, struct.pack('<' + pk, q))[0]
            if fp_ == fp_ and fq_ == fq_ and abs(fp_) != float('inf') and abs(fq_) != float('inf'):
                if abs(fp_ - fq_) > maxabs:
                    maxabs, maxabs_at = abs(fp_ - fq_), i
        if nmis == 0:
            return 'EQUIV', 'only NaN payloads differ'
        f = struct.Struct('<f' if typ == 'f32' else '<d')
        detail = f'{nmis}/{len(x)} differ, max {mx} ulp at [{worst}], max abs err {maxabs:.3g}'
        return ('ULP' if policy == 'ulp' else 'DIFF'), detail
    x, y = unpack(typ, a), unpack(typ, b)
    if len(x) != len(y):
        return 'DIFF', 'length'
    bad = [i for i, (p, q) in enumerate(zip(x, y)) if p != q]
    return 'DIFF', f'{len(bad)}/{len(x)} elements differ, first at [{bad[0]}]: {x[bad[0]]} vs {y[bad[0]]}'
