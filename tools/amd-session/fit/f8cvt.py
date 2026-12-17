# v_cvt_pk_fp8_f32 / bf8 on gfx950 (OCP): the simulator's float_to_f8 (ported) against the card, over fit/scalar.txt lines 2 and 3. python3 -I fit/f8cvt.py <scalar.txt>
import sys, struct, math
def f32(u): return struct.unpack("<f", struct.pack("<I", u & 0xffffffff))[0]
def sim(x, e4):
    mant, bias, mx = (3, 7, 448.0) if e4 else (2, 15, 57344.0)
    sign = 0x80 if math.copysign(1, x) < 0 else 0
    nan = sign | 0x7f
    if x != x: return 0xff if e4 else 0xfe   # measured: the NaN is 0xff (fp8) / 0xfe (bf8) whatever its sign
    if math.isinf(x): return (sign | 0x7c) if not e4 else nan
    a = abs(x)
    if a == 0: return sign
    emin = 1 - bias; e = max(math.frexp(a)[1] - 1, emin); step = math.ldexp(1.0, e - mant); n = round(a / step)   # python round = half-even
    v = n * step
    if v > mx: return (sign | 0x7c) if not e4 else nan   # measured: the overflow test is on the rounded value (448 < a < 464 gives 0x7e, 464 gives 0x7e by ties-to-even, above gives the NaN)
    if v == 0: return sign
    if v < math.ldexp(1.0, emin): return sign | n
    ve = math.frexp(v)[1] - 1; m = int(math.ldexp(v, mant - ve)) - (1 << mant)
    return sign | ((ve + bias) << mant) | m
L = [l.split() for l in open(sys.argv[1])]
for w, e4, nm in ((2, True, "fp8"), (3, False, "bf8")):
    rows = [(int(l[1], 16), int(l[2], 16), int(l[3], 16)) for l in L if l[0] == str(w)]
    miss = {}; n = ok = 0
    for x, y, o in rows:
        for xi, sh in ((x, 0), (y, 8)):
            v = f32(xi); want = (o >> sh) & 0xff
            if sh == 8: continue   # the second input goes to byte 1 only when the kernel packs two; the probe reads the low byte
            n += 1; g = sim(v, e4)
            if g == want: ok += 1
            else:
                k = "NaN" if v != v else "inf" if math.isinf(v) else "overflow" if abs(v) > (448 if e4 else 57344) else "finite"
                miss.setdefault(k, []).append(("%.9g" % v, "%02x" % g, "%02x" % want))
    print(nm, "simulator rule vs card:", ok, "of", n, {k: (len(v), v[:4]) for k, v in miss.items()})
