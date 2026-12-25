# f32 K=1 MFMA forms: fused (one rounding of a*b+c) vs product rounded first. python3 -I fit/f32k1.py <res dir> <vec dir>
import sys, struct
from fractions import Fraction as F
import math
def val(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def rnd(x):  # Fraction -> f32 bits RNE
    if x == 0: return 0
    s = 1 if x < 0 else 0; x = abs(x)
    e = math.floor(math.log2(x)) if x >= 1 else -(math.ceil(math.log2(1/x)))
    while F(2)**e > x: e -= 1
    while F(2)**(e+1) <= x: e += 1
    e = max(e, -126); ulp = F(2)**(e-23); q = x/ulp; n = int(q); r = q-n
    if r > F(1,2) or (r == F(1,2) and n & 1): n += 1
    v = n*ulp
    if v >= F(2)**128: return s<<31 | 0x7f800000
    b = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    return s<<31 | b
for f in (22,23,24):
    V=[l.replace('|',' ').split() for l in open(sys.argv[2]+"/f%d.txt"%f) if l.strip()]; R=[int(l,16) for l in open(sys.argv[1]+"/p%d.res"%f)]
    ok=ok2=n=0; bad=[]
    for v,r in zip(V,R):
        a,b,c=[int(x,16) for x in v]; fa,fb,fc=val(a),val(b),val(c)
        if any(x!=x or abs(x)==float('inf') for x in (fa,fb,fc)):
            exp = fa*fb+fc
            g = r&0x7fffffff > 0x7f800000
            n+=1; ok+= (exp!=exp and (r&0x7f800000)==0x7f800000 and (r&0x7fffff)!=0) or (exp==exp and val(r)==exp); ok2+=1; continue
        ex = F(fa)*F(fb)+F(fc); g = rnd(ex)
        p = rnd(F(fa)*F(fb)); g2 = rnd(F(val(p))+F(fc))
        n+=1; ok += (g==r) or (g==0 and r&0x7fffffff==0 and False); ok2 += (g2==r)
        if g!=r and len(bad)<3: bad.append((v,"%08x"%g,"%08x"%r))
    print(f, "fused %d/%d  product-first %d/%d"%(ok,n,ok2,n), bad)
