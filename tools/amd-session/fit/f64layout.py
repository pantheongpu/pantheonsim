# f64 MFMA lane layouts from the one-hot vectors of v/d<form>.bin (gen_all.py) and results out/d<form>.out. python3 -I fit/f64layout.py <out dir> <vec dir> <form>
import sys, struct
D, V, form = sys.argv[1], sys.argv[2], int(sys.argv[3]); nreg = 4 if form == 1 else 1
per = 128 + 64*nreg
ins = open("%s/d%d.bin" % (V, form), "rb").read(); outs = open("%s/d%d.out" % (D, form), "rb").read()
n = len(ins)//(8*per)
I = struct.unpack("<%dQ" % (n*per), ins); O = struct.unpack("<%dQ" % (n*64*nreg), outs)
def d(u): return struct.unpack("<d", struct.pack("<Q", u))[0]
def out(v): return O[v*64*nreg:(v+1)*64*nreg]
print("A one-hot lane -> output (lane,reg) set with value 1.0 (B all ones)")
for i in range(64):
    o = out(i); nz = [(j//nreg, j%nreg) for j, x in enumerate(o) if x]
    if i < 20 or i % 16 == 0: print(" A lane", i, "->", len(nz), "outputs", nz[:20], "val", {d(o[j*nreg+k]) for j, k in nz})
print("B one-hot lane")
for i in range(64):
    o = out(64+i); nz = [(j//nreg, j%nreg) for j, x in enumerate(o) if x]
    if i < 20 or i % 16 == 0: print(" B lane", i, "->", len(nz), "outputs", nz[:20])
print("C one-hot (lane,reg) -> output")
bad = 0
for i in range(64*nreg):
    o = out(128+i); nz = [j for j, x in enumerate(o) if x]
    if nz != [i]: bad += 1
print(" C one-hot not identity at", bad, "of", 64*nreg)
