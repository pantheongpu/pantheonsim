# smfmac 16x16x32 f16 (form 1): read the selected K positions per A row from the "ones" vectors. python3 -I fit/smfmac.py <out dir> <vec dir> [cb ab]
import sys, struct, math
D, V = sys.argv[1], sys.argv[2]
def load(path, fmt):
    d = open(path, "rb").read(); return struct.unpack("<%d%s" % (len(d)//struct.calcsize(fmt), fmt), d)
def h2f(u): return struct.unpack("<e", struct.pack("<H", u))[0]
vin = load("%s/s1.bin" % V, "I")   # 64 lanes x 7 words per vector
def vec(v): return vin[v*448:(v+1)*448]
NV = len(vin)//448
def run(cb, ab):
    out = load("%s/s1_%d_%d.out" % (D, cb, ab), "I")
    return lambda v: out[v*256:(v+1)*256]    # 64 lanes x 4 regs
# vectors: 0..5 pass0 valid, 6..11 pass1 valid, 12..15 pass0 random idx, 16..23 value vectors (valid)
def mask_rows(cb, ab, v0, v1):
    # D[row r][col c] at lane (c + 16*(r//4)) reg r%4 -> (lane, reg) = (c + 16*(r//4), r%4)
    o = run(cb, ab); res = []
    for k in range(2):
        pass
    return o
if __name__ == "__main__":
    cb, ab = int(sys.argv[3]), int(sys.argv[4])
    o = run(cb, ab)
    for v in (0, 1, 6, 12):
        out = o(v); w = vec(v)
        print("vector", v, "idx words of lanes 0,1,16,17:", ["%08x" % w[l*7+6] for l in (0, 1, 16, 17)])
        # D row r: lanes c + 16*(r//4), reg r%4 ; B[k][c] = 2^(k-8) for k<16 (pass0) so D = sum of selected 2^(k-8) -- decode set bits
        for r in (0, 1, 2, 3, 4):
            val = struct.unpack("<f", struct.pack("<I", out[(0 + 16*(r//4))*4 + r % 4]))[0]
            print("  row", r, "D[r][c0] =", val, "-> k set", [k for k in range(16) if (round(val * 256) >> k) & 1] if val == val else None)
