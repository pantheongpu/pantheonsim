# Fits each recorded form (tools/fttn/amd_mfma_probe.cpp, run by card-run-amd-forms.sh) to the CDNA1/2/3 models of tools/mfma-models/model_ref.py: amd_mfma_fit.py <dir with f<n>.res>. Our own script; python3 -I.
import sys, os, struct
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "tools", "mfma-models"))
import model_ref as M
FORMS = {1:("h",16),2:("h",8),3:("h",4),4:("h",4),5:("h",4),6:("h",32),7:("h",16),8:("b",16),9:("b",8),10:("b",4),11:("b",4),12:("b",4),13:("b",32),14:("b",16),15:("e",32),16:("g",32),17:("e",16),18:("F",8),19:("F",4)}
def fitform(vec, res, fmt, K, models=("cdna1","cdna2","cdna3")):
    V = [l for l in open(vec) if l.strip()]; R = [l.strip() for l in open(res) if l.strip()]
    out = {}
    for m in models: out[m] = [0, 0, []]
    for i, (l, r) in enumerate(zip(V, R)):
        p = l.replace("|", " ").split(); a = p[:K]; b = p[K:2*K]; c = M.f32val(int(p[2*K], 16))
        if fmt == "F":
            fa = [struct.unpack("<f", struct.pack("<I", int(x, 16)))[0] for x in a]; fb = [struct.unpack("<f", struct.pack("<I", int(x, 16)))[0] for x in b]
        else:
            fa = [M.decode(fmt, int(x, 16)) for x in a]; fb = [M.decode(fmt, int(x, 16)) for x in b]
        want = int(r, 16); wn = (want & 0x7f800000) == 0x7f800000 and (want & 0x7fffff)
        for m in models:
            try: d = M.model_dot(m, fmt, fmt, fa, fb, c)
            except Exception as e: d = None
            if d is None: out[m][1] += 1; continue
            g = M.f32bits(d) if d == d else 0x7fc00000
            ok = int(bool((g == want) or (d != d and wn)))
            out[m][0] += ok; out[m][1] += 1
            if not ok and len(out[m][2]) < 3: out[m][2].append((i + 1, "%08x" % g, r))
    return out
if __name__ == "__main__":
    d = sys.argv[1]
    for f in sorted(FORMS):
        res = "%s/f%d.res" % (d, f)
        if not os.path.exists(res): print(f, "no result"); continue
        fmt, K = FORMS[f]; o = fitform(os.path.join(ROOT, "amd/tests/data/card/matrix-forms/f%d.txt" % f), res, fmt, K)
        print(f, fmt, K, {m: "%d/%d" % (v[0], v[1]) for m, v in o.items()}, {m: v[2][:1] for m, v in o.items() if v[2]})
