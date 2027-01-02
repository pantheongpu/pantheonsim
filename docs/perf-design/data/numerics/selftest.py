#!/usr/bin/env python3
"""Self-test of the three comparison scripts of section 26 (no card, no simulator): synthetic hash files and
binaries with known differences. Run: selftest.py. mutations.sh copies the scripts, damages each in a named way
and requires this test to fail (the mutation evidence of the section)."""
import os, struct, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))

def run(script, *args):
    return subprocess.run([sys.executable, "-I", os.path.join(HERE, script), *args], capture_output=True, text=True, check=True).stdout

def check(cond, what):
    if not cond:
        print("FAIL:", what); sys.exit(1)

d = tempfile.mkdtemp()
def w(name, text, mode='w'):
    p = os.path.join(d, name)
    with open(p, mode) as f: f.write(text)
    return p

# hcmp.py: launch 1 allocation 2 differs, launch 0 equal; one allocation only in b
ha = w("a.h", "NUM L0 A0 16 aa\nNUM L1 A2 800 bb\nNUM L1 A3 8 cc\n")
hb = w("b.h", "NUM L0 A0 16 aa\nNUM L1 A2 800 b2\nNUM L1 A3 8 cc\nNUM L2 A0 4 dd\n")
out = run("hcmp.py", ha, hb)
check("compared 3 differ 1 only-in-a 0 only-in-b 1" in out, "hcmp counts: " + out)
check("[(1, 2)]" in out, "hcmp first differing")

# wcmp.py: three float words, one differs by one unit in the last place, one doubles case
fa = struct.pack('<3f', 1.0, 2.0, 3.0)
fb = struct.pack('<3I', struct.unpack('<I', fa[:4])[0], struct.unpack('<I', fa[4:8])[0], struct.unpack('<I', fa[8:])[0] + 1)
pa, pb = w("fa", fa, 'wb'), w("fb", fb, 'wb')
out = run("wcmp.py", pa, pb)
check("differ 1 bits 1" in out and "max ulp(word diff) 1" in out, "wcmp f32: " + out)
da = struct.pack('<2d', 1.0, 5.0); db = struct.pack('<2d', 1.0, 5.0 + 2 ** -50)
out = run("wcmp.py", w("da", da, 'wb'), w("db", db, 'wb'), "f64")
check("doubles differ 1" in out, "wcmp f64: " + out)

# sfu_cmp.py needs n = 2^22 inputs x 16 words per pass: build small files through its NF/n constants by monkey-patching is
# not possible, so the test feeds it the real shape with two sparse differences (4M * 16 * 4 = 256 MB per file is too big
# for a test), hence it is exercised only through its parsing helper on a reduced copy:
src = open(os.path.join(HERE, "sfu_cmp.py")).read().replace("n = 1 << 22", "n = 8")
red = w("sfu_small.py", src)
for p in (0, 1, 2):
    a = [0] * (8 * 16); b = list(a)
    if p == 1: b[3 * 16 + 5] = 7           # input 3, function "rsqrt" (index 5) differs in pass 1
    w("a.p%d.bin" % p, struct.pack('<%dI' % len(a), *a), 'wb'); w("b.p%d.bin" % p, struct.pack('<%dI' % len(b), *b), 'wb')
out = subprocess.run([sys.executable, "-I", red, os.path.join(d, "a"), os.path.join(d, "b")], capture_output=True, text=True, check=True).stdout
rows = [l for l in out.splitlines() if "differ" in l and " differ " in l]
bad = [l for l in rows if not l.split()[3] == "0"]
check(len(rows) == 48, "sfu rows %d" % len(rows))
check(len(bad) == 1 and bad[0].startswith("pass1 rsqrt "), "sfu differing rows: %s" % bad)
print("numerics selftest: ok")
