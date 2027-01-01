#!/usr/bin/env python3
# wcmp.py a.bin b.bin [f32|f64] : words (4 bytes) differing, bits differing, largest relative difference under the given reading
import sys, struct
a = open(sys.argv[1], 'rb').read(); b = open(sys.argv[2], 'rb').read()
rd = sys.argv[3] if len(sys.argv) > 3 else 'f32'
n = min(len(a), len(b)) // 4 * 4
wa = struct.unpack('<%dI' % (n // 4), a[:n]); wb = struct.unpack('<%dI' % (n // 4), b[:n])
dw = [i for i in range(len(wa)) if wa[i] != wb[i]]
bits = sum(bin(wa[i] ^ wb[i]).count('1') for i in dw)
print("size", len(a), len(b), "words", len(wa), "differ", len(dw), "bits", bits)
if rd == 'f64':
    m = n // 8 * 8
    da = struct.unpack('<%dd' % (m // 8), a[:m]); db = struct.unpack('<%dd' % (m // 8), b[:m])
    ds = [i for i in range(len(da)) if struct.pack('<d', da[i]) != struct.pack('<d', db[i])]
    rel = [abs(da[i] - db[i]) / abs(db[i]) for i in ds if db[i] != 0 and db[i] == db[i] and abs(db[i]) != float('inf') and da[i] == da[i]]
    ulp = [abs(struct.unpack('<q', a[i*8:i*8+8])[0] - struct.unpack('<q', b[i*8:i*8+8])[0]) for i in ds]
    print("doubles differ", len(ds), "max rel", max(rel) if rel else 0, "max ulp", max(ulp) if ulp else 0)
    print("first", [(i, da[i], db[i]) for i in ds[:3]])
else:
    fa = struct.unpack('<%df' % (n // 4), a[:n]); fb = struct.unpack('<%df' % (n // 4), b[:n])
    rel = [abs(fa[i] - fb[i]) / abs(fb[i]) for i in dw if fb[i] != 0 and fb[i] == fb[i] and abs(fb[i]) != float('inf') and fa[i] == fa[i]]
    ulp = [abs(wa[i] - wb[i]) for i in dw]
    print("floats differ", len(dw), "max rel", max(rel) if rel else 0, "max ulp(word diff)", max(ulp) if ulp else 0)
    print("first", [(i, hex(wa[i]), hex(wb[i]), fa[i], fb[i]) for i in dw[:3]])
