#!/usr/bin/env python3
"""Replay of the B200 cuDNN FP8 attention tie probe of 2026-12-19 (#664, #733); no GPU, standard library only.

    python3 -I tools/tcpapers/fp8_tie_check.py <repo>            prints the findings
    python3 -I tools/tcpapers/fp8_tie_check.py <repo> --check    the CI test: holds them to the pinned numbers

Inputs: nvidia/tests/data/card/b200/probes/fp8tie/fp8attn_tie_dumps.txt.xz, 450 dumps of nvidia/tests/e2e/dnn_fp8_attention_probe.cu run with PROBE_TIE=1: B 1, H 2, Sq 4, D 16, Skv 8 or 16,
random E4M3 Q and K, V = identity (so the O row is the P8 row), only row 0 of head 0 has a query (the other rows are uniform), so amax_S is the card's own 1 / denominator of that row;
two scale_O (64, 96) per input so that one O code is never ambiguous. scale_S 100 (descale_S 0.01): 100 inputs, scale_S 1, 2, 3, 5, 10: 25 inputs each.
For scale_S 100 the row maximum has e * scale_S = 100 exactly, the tie between the E4M3 values 96 (code 108) and 104 (code 109); the card's code is read from O (the codes both scale_O allow).
What the data show (pinned below; NO rule reproduces all rows, so the simulator keeps its model):
 * 52 rows give 96, 47 give 104, one is ambiguous (both codes consistent);
 * with Skv 16 and the maximum in the second group of 8 columns (29 rows) the card gives 96 in every row;
 * in the first group (and in every Skv 8 row) 104 or 96: 104 when amax_S * (the exact sum of exp) < 1, i.e. when the card's denominator is above the exact one, else 96: 54 of those 70 rows, 83 of all 99 decided rows
   (Skv 8: 42 of 49, the misses within 1.5e-7 of the boundary; Skv 16 first group: 12 of 21, misses far from it; the card's denominator differs from the exact sum by about 2e-6 relative);
 * the P8 of small elements is not the model's (the model's code is inconsistent with the card's O in 200 of 1200 elements at scale_S 100 and in 51 to 77 of 296 at scale_S 1 to 10)."""
import bisect, collections, lzma, math, os, struct, sys

PIN = {"rows": 99, "ambiguous": 1, "code96": 52, "code104": 47, "skv16_second_group": (29, 29),   # (rows, rows with 96)
       "first_group_rule": (54, 70), "all_rule": (83, 99),
       "element_mismatch": {"100": (200, 1200), "1": (77, 296), "2": (61, 296), "3": (72, 296), "5": (52, 296), "10": (51, 296)}}


def dec(c):
    s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 15; m = c & 7
    return s * (m / 8 * 2 ** -6 if e == 0 else (1 + m / 8) * 2 ** (e - 7))


POS = sorted((dec(c), c) for c in range(0x7f))
VALS = [v for v, _ in POS]
f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]


def enc(x):   # E4M3, round to nearest even, saturating at 448
    a = abs(x); sg = 0x80 if x < 0 else 0
    if a >= 448: return sg | 0x7e
    i = bisect.bisect_left(VALS, a); lo = POS[max(i - 1, 0)]; hi = POS[min(i, len(POS) - 1)]
    c = lo[1] if a - lo[0] < hi[0] - a else hi[1] if a - lo[0] > hi[0] - a else (lo[1] if lo[1] % 2 == 0 else hi[1])
    return sg | c


def load(path):
    out = []
    for t in lzma.open(path, "rt").read().split("name ")[1:]:
        L = t.split("\n"); d = {"name": L[0].strip()}
        w = L[1].split(); d.update(Sq=int(w[5]), Skv=int(w[7]), D=int(w[9]))
        w = L[2].split(); d.update(ds=float(w[7]), ss=float(w[9]), so=float(w[11]), attn=float(w[13]))
        d["amaxS"] = float(L[3].split()[1])
        for l in L[4:]:
            if l[:2] in ("Q ", "K ", "O "): d[l[0]] = bytes.fromhex(l[2:])
        out.append(d)
    return out


def scores(d):
    q = [dec(b) for b in d["Q"][:d["D"]]]
    return [sum(a * b for a, b in zip(q, [dec(x) for x in d["K"][j * d["D"]:(j + 1) * d["D"]]])) * d["attn"] for j in range(d["Skv"])]


def main():
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "."
    ds = load(os.path.join(root, "nvidia/tests/data/card/b200/probes/fp8tie/fp8attn_tie_dumps.txt.xz"))
    by = collections.defaultdict(dict)
    for d in ds: by[d["name"][:-4]][int(d["name"][-2:])] = d
    codes = [(dec(c), c) for c in range(0x7f)]
    cands = lambda d, j, l: {c for v, c in codes if enc(f32(v * d["ds"] / l * d["so"])) == d["O"][j]}
    mism = collections.defaultdict(lambda: [0, 0]); res = collections.Counter(); ok = collections.Counter(); first = [0, 0]; second = [0, 0]
    for k, p in by.items():
        d, e = p[64], p[96]; s = scores(d); m = max(s); jm = s.index(m); l = 1 / d["amaxS"]; ss = k.split("_")[1][1:]
        for j in range(d["Skv"]):
            c = cands(d, j, l) & cands(e, j, l)
            mism[ss][1] += 1; mism[ss][0] += enc(f32(math.exp(s[j] - m) * d["ss"])) not in c
        if ss != "100": continue
        c = cands(d, jm, l) & cands(e, jm, l)
        y = 1 if c == {109} else 0 if c == {108} else None
        if y is None: res["ambiguous"] += 1; continue
        res["rows"] += 1; res["code104" if y else "code96"] += 1
        le = sum(math.exp(x - m) for x in s)
        pred = 0 if jm >= 8 else (1 if d["amaxS"] * le - 1 < 0 else 0)
        if jm >= 8: second[0] += 1; second[1] += y == 0
        else: first[0] += 1; first[1] += pred == y
        ok["all"] += pred == y
    got = {"rows": res["rows"], "ambiguous": res["ambiguous"], "code96": res["code96"], "code104": res["code104"], "skv16_second_group": (second[0], second[1]),
           "first_group_rule": (first[1], first[0]), "all_rule": (ok["all"], res["rows"]), "element_mismatch": {k: tuple(v) for k, v in mism.items()}}
    for k, v in got.items(): print(f"{k:22s} {v}")
    if "--check" in sys.argv:
        if got != PIN:
            print("FAIL: pinned", PIN); return 1
        print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
