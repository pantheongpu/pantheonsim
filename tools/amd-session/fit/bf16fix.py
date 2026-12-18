import sys, math; sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models"))
import model_ref as M, struct
def dec(fmt, x):
    return struct.unpack('<f', struct.pack('<I', x))[0] if fmt == 'F' else M.decode(fmt, x)
TWO128 = 2.0**128
def card_model(a, b, c, fixes=True, fmt='b'):
    d = M.model_dot('cdna3', fmt, fmt, a, b, c)
    if not fixes: return d
    if c == c and abs(c) != math.inf and all(x == x and abs(x) != math.inf for x in a + b):
        ps = [x*y for x, y in zip(a, b)]
        pos = any(p >= TWO128 for p in ps); neg = any(p <= -TWO128 for p in ps)
        if pos and neg: return float('nan')
        if pos: return math.inf
        if neg: return -math.inf
    if d == 0 and math.copysign(1, d) < 0: return 0.0
    return d
def run(vec, res, K, show=0, fixes=True, fmt='b'):
    V = [l for l in open(vec) if l.strip()]; R = [l.strip() for l in open(res) if l.strip()]
    miss = []; nan_words = {}
    for i, (l, r) in enumerate(zip(V, R)):
        p = l.replace('|', ' ').split(); a = [dec(fmt, int(x, 16)) for x in p[:K]]; b = [dec(fmt, int(x, 16)) for x in p[K:2*K]]; c = M.f32val(int(p[2*K], 16))
        d = card_model(a, b, c, fixes, fmt); g = M.f32bits(d) if d == d else 0x7fc00000; want = int(r, 16)
        wn = (want & 0x7f800000) == 0x7f800000 and (want & 0x7fffff)
        if wn: nan_words[want] = nan_words.get(want, 0) + 1
        if not (g == want or (d != d and wn)): miss.append((i+1, "%08x" % g, "%08x" % want, p[2*K]))
    return len(V), miss, nan_words
if __name__ == "__main__":
    n, miss, nw = run(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    print(sys.argv[1].split('/')[-1], sys.argv[2].split('/')[-4:-2], "match %d/%d" % (n-len(miss), n), "NaN words", {"%08x" % k: v for k, v in nw.items()}, miss[:4])
