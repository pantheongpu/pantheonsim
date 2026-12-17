# full check of the smfmac rule on every vector: D[r][c] = sum over groups g, values j of A[lane r+16g][j] * B[8g + 4*(j//2) + idx(j)][c], idx byte = (own lane's index word >> 8*sel) with sel = abid if cbsz == 0 else RULE
import sys, struct
D, V, form = sys.argv[1], sys.argv[2], int(sys.argv[3]); sel_rule = sys.argv[4] if len(sys.argv) > 4 else "abid-if-cbsz0"
def load(path, fmt):
    d = open(path, "rb").read(); return struct.unpack("<%d%s" % (len(d)//struct.calcsize(fmt), fmt), d)
def h(u): return struct.unpack("<e", struct.pack("<H", u))[0]
vin = load("%s/s%d.bin" % (V, form), "I")
rows, ngr, kper, nreg = (16, 4, 32, 4) if form == 1 else (32, 2, 16, 16)
NV = len(vin)//448
cfgs = [(cb, ab) for cb in range(4) for ab in range(4)] if form == 1 else [(0, ab) for ab in range(4)]
tot = ok = 0; bad = {}
for cb, ab in cfgs:
    out = load("%s/s%d_%d_%d.out" % (D, form, cb, ab), "I")
    sel = ab if cb == 0 else 0
    good = 0
    for v in range(NV):
        w = vin[v*448:(v+1)*448]
        for lane in range(64):
            row, g = lane % rows, lane // rows
        # B[k][c]: lane l holds column l%rows, k = 8*(l//rows)+j
        B = lambda k, c: h(((w[(c + rows*(k//8))*7 + 2 + (k % 8)//2] >> (16*((k % 8) % 2))) & 0xffff))
        okv = True
        for lane in range(64):
            c = lane % rows; rb = lane // rows
            for reg in range(nreg):
                r = (4*rb + reg % 4 + 8*(reg//4)) if form == 1 or True else 0
                if form == 1: r = 4*rb + reg
                else: r = 8*(reg//4) + 4*rb + reg % 4
                s = 0.0
                for g in range(ngr):
                    ln = r + rows*g
                    a = [h((w[ln*7 + j//2] >> (16*(j % 2))) & 0xffff) for j in range(4)]
                    idx = (w[ln*7 + 6] >> (8*sel)) & 255
                    for j in range(4):
                        i2 = (idx >> (2*j)) & 3; k = 8*g + 4*(j//2) + i2
                        s += a[j] * B(k, c)
                got = struct.unpack("<f", struct.pack("<I", out[(v*64 + lane)*nreg + reg]))[0]
                if got != s: okv = False
        good += okv
    print("form", form, "cbsz", cb, "abid", ab, "vectors matching", good, "/", NV)
