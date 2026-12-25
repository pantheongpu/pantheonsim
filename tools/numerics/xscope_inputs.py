#!/usr/bin/env python3
"""Extreme-value inputs for the f32 math instructions of two devices, and the comparison of their results, after Xscope (Guo and
Gopalakrishnan et al., HPDC 2022): the inputs where two implementations of the same function part ways are at the edges of its range,
not in the middle of it.

  xscope_inputs.py gen <fn> [--out FILE]        the inputs, one f32 hex word per line
  xscope_inputs.py compare <fn> IN A B          two devices' results on those inputs (one f32 hex word per line each): where and how they differ
  xscope_inputs.py ref <fn> IN [--out FILE]     a reference's results (Python's libm in double, rounded to f32 toward nearest)
  xscope_inputs.py selftest

fn: rcp rsq sqrt exp2 log2 sin cos (the GPU instructions v_rcp_f32 v_rsq_f32 v_sqrt_f32 v_exp_f32 v_log_f32 v_sin_f32 v_cos_f32; sin and cos
take their argument in turns, as AMD's do). The inputs: every binade's first and last value and their neighbours, the subnormals'
edges, signed zeros, infinities, NaNs, and per function the points where its result changes class (overflow of exp2, the 1.0 of log2,
the quarter turns of sin and cos).

`compare` classes a difference as `class` (one result is a NaN, an infinity, a zero or a subnormal and the other is not -- the
differences a program notices), or `ulp` (both are finite normal numbers; the distance in units in the last place). It prints JSON.

Our own script. Run it with python3 -I. Standard library only.
"""
import json
import math
import struct
import sys

FNS = ("rcp", "rsq", "sqrt", "exp2", "log2", "sin", "cos")


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def flt(w):
    return struct.unpack("<f", struct.pack("<I", w & 0xFFFFFFFF))[0]


def to_f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def inputs(fn):
    out = set()
    for sign in (0, 0x80000000):
        for e in range(0, 255):                       # every binade: first, second, a middle one and the last two values
            base = e << 23
            for frac in (0, 1, 0x400000, 0x7FFFFE, 0x7FFFFF):
                out.add(sign | base | frac)
        out.add(sign | 0x7F800000)                    # inf
        out.add(sign | 0x7FC00000)                    # quiet NaN
        out.add(sign | 0x7F800001)                    # signalling NaN
        out.add(sign)                                 # zero
    special = {
        "exp2": [-150.0, -149.0, -126.0, -125.5, -1.0, -0.5, 0.0, 0.5, 1.0, 127.0, 127.99999, 128.0, 129.0],
        "log2": [0.5, 1.0, 1.0000001, 0.99999994, 2.0, 1e-45, 1.1754944e-38, 3.4028235e38],
        "sin": [0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 256.0, 65536.0, 8388608.0, 0.0078125, 0.00390625],
        "cos": [0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 256.0, 65536.0, 8388608.0, 0.0078125, 0.00390625],
    }.get(fn, [])
    for v in special:
        for d in (-1, 0, 1):
            w = bits(v) + d
            out.add(w & 0xFFFFFFFF)
            out.add((bits(-v) + d) & 0xFFFFFFFF)
    return sorted(out)


def ref(fn, w):
    x = flt(w)
    if math.isnan(x):
        return 0x7FC00000
    try:
        if fn == "rcp":
            r = math.copysign(math.inf, x) if x == 0 else 1.0 / x
        elif fn == "rsq":
            r = math.inf if x == 0 else math.nan if x < 0 else 0.0 if math.isinf(x) else 1.0 / math.sqrt(x)
        elif fn == "sqrt":
            r = math.nan if x < 0 else math.sqrt(x)
        elif fn == "exp2":
            r = 0.0 if x == -math.inf else math.inf if x == math.inf else 2.0 ** x
        elif fn == "log2":
            r = -math.inf if x == 0 else math.nan if x < 0 else math.inf if math.isinf(x) else math.log2(x)
        elif fn in ("sin", "cos"):
            r = math.nan if math.isinf(x) else (math.sin if fn == "sin" else math.cos)(2 * math.pi * math.fmod(x, 1.0))
        else:
            sys.exit("unknown function " + fn)
    except (OverflowError, ValueError, ZeroDivisionError):
        r = math.inf
    return bits(to_f32(r)) if not math.isnan(r) else 0x7FC00000


def cls(w):
    e, f = (w >> 23) & 255, w & 0x7FFFFF
    return "nan" if e == 255 and f else "inf" if e == 255 else ("zero" if f == 0 else "sub") if e == 0 else "norm"


def ulp_index(w):
    return -(w & 0x7FFFFFFF) if w >> 31 else (w & 0x7FFFFFFF)       # a line of f32 values: adjacent words are adjacent values


def compare(ins, a, b, limit=10):
    kinds, ex, hist = {}, [], {}
    for w, x, y in zip(ins, a, b):
        if x == y or (cls(x) == "nan" and cls(y) == "nan"):
            continue
        if cls(x) != cls(y) or cls(x) != "norm":
            if cls(x) == "zero" and cls(y) == "zero":       # +0 against -0
                kind = "zero_sign"
            else:
                kind = "class"
        else:
            d = abs(ulp_index(x) - ulp_index(y))
            kind = "ulp"
            hist[d if d < 8 else "8+"] = hist.get(d if d < 8 else "8+", 0) + 1
        kinds[kind] = kinds.get(kind, 0) + 1
        if len(ex) < limit and kind in ("class", "ulp") and (kind == "class" or len(ex) < limit // 2 or kinds[kind] <= limit):
            ex.append({"in": "%08x" % w, "a": "%08x" % x, "b": "%08x" % y, "kind": kind})
    return {"inputs": len(ins), "differ": sum(kinds.values()), "kinds": kinds, "ulp_histogram": {str(k): v for k, v in sorted(hist.items(), key=lambda kv: str(kv[0]))}, "examples": ex}


def words(path):
    return [int(l.split()[0], 16) for l in open(path) if l.strip() and not l.startswith("#")]


def selftest():
    fail = 0

    def check(ok, what):
        nonlocal fail
        print(("ok    " if ok else "FAIL  ") + what)
        fail += 0 if ok else 1

    for fn in FNS:
        ins = inputs(fn)
        check(len(ins) > 2000 and len(set(ins)) == len(ins), "%s: %d inputs, distinct" % (fn, len(ins)))
        check(0 in ins and 0x80000000 in ins and 0x7F800000 in ins and 0x00000001 in ins and 0x7F7FFFFF in ins, "%s: zero, inf, the smallest subnormal and the largest finite value are in" % fn)
    ins = inputs("rcp")
    r = [ref("rcp", w) for w in ins]
    check(compare(ins, r, r)["differ"] == 0, "identical results do not differ")
    check(ref("rcp", bits(4.0)) == bits(0.25) and ref("sqrt", bits(9.0)) == bits(3.0) and ref("exp2", bits(3.0)) == bits(8.0) and ref("log2", bits(8.0)) == bits(3.0), "the reference on exact cases")
    check(ref("sin", bits(0.25)) == bits(1.0) and ref("cos", bits(0.5)) == bits(-1.0), "sin and cos take turns")
    # a device that returns 0 for the subnormal results and one ulp off elsewhere: both kinds are found and classed
    b = list(r)
    i0 = next(i for i, w in enumerate(r) if cls(w) == "sub" or cls(w) == "inf")
    b[i0] = 0
    i1 = next(i for i, w in enumerate(r) if cls(w) == "norm")
    b[i1] = r[i1] + 1
    out = compare(ins, r, b)
    check(out["kinds"].get("class", 0) == 1 and out["kinds"].get("ulp", 0) == 1 and out["ulp_histogram"] == {"1": 1}, "a class difference and a one-ulp difference are told apart")
    check(compare([1], [0], [0x80000000])["kinds"] == {"zero_sign": 1}, "+0 against -0 is its own kind")
    check(compare([1], [0x7FC00000], [0x7FC00001])["differ"] == 0, "two NaNs are the same result")
    return fail


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "selftest":
        sys.exit(1 if selftest() else 0)
    if cmd in ("gen", "ref", "compare") and (len(sys.argv) < 3 or sys.argv[2] not in FNS):
        sys.exit("function: " + " ".join(FNS))
    out = open(sys.argv[sys.argv.index("--out") + 1], "w") if "--out" in sys.argv else sys.stdout
    if cmd == "gen":
        for w in inputs(sys.argv[2]):
            out.write("%08x\n" % w)
    elif cmd == "ref":
        for w in words(sys.argv[3]):
            out.write("%08x\n" % ref(sys.argv[2], w))
    elif cmd == "compare":
        ins, a, b = words(sys.argv[3]), words(sys.argv[4]), words(sys.argv[5])
        if not (len(ins) == len(a) == len(b)):
            sys.exit("%d inputs, %d and %d results" % (len(ins), len(a), len(b)))
        print(json.dumps(compare(ins, a, b), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
