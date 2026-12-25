#!/usr/bin/env python3
"""A replica of the e4m3 / e5m2 .kind::f8f6f4 kernels of nvidia/tests/e2e/mma_blockscale.cu (same inputs, same hash) under two rules: the exact sum cut toward zero (the old
sm_120 rule, exec::mma_narrow_sum) and kSm120Fp8Rule (chunk 32, cut 25 bits down, f32 result cut toward zero). Prints both hashes next to the card transcript's
(nvidia/tests/data/lowprec/ptx120.rtx-pro-6000-server.txt). Not a simulator run. python3 -I, no packages.\n"""
import struct, math, sys
from fractions import Fraction
M32=0xffffffff
def dec(b,e5):
    s=-1 if b>>7 else 1
    if e5:
        e=(b>>2)&31; m=b&3
        if e==31: return float('nan') if m else s*float('inf')
        return s*(math.ldexp(1+m/4,e-15) if e else math.ldexp(m/4,-14))
    e=(b>>3)&15; m=b&7
    if e==15 and m==7: return float('nan')
    return s*(math.ldexp(1+m/8,e-7) if e else math.ldexp(m/8,-6))
def split(x,emin):
    fr=Fraction(x); n,d=abs(fr).numerator,abs(fr).denominator
    e=n.bit_length()-d.bit_length()
    if Fraction(2)**e>abs(fr): e-=1
    return fr,max(e,emin)
def trunc(q): return int(q) if q>=0 else -int(-q)
def newrule(a,b,c,ea,eb):   # fp8_dot port, rule 32/26/23 f32
    inf=float('inf'); nan=False;pos=neg=False;t=[]
    for x,y in zip(a,b):
        if x!=x or y!=y: nan=True;continue
        if abs(x)==inf or abs(y)==inf:
            if x==0 or y==0: nan=True
            elif (x<0)!=(y<0): neg=True
            else: pos=True
            continue
        if x==0 or y==0: continue
        fx,e1=split(x,ea);fy,e2=split(y,eb); t.append((fx*fy,e1+e2))
    if c!=c: nan=True
    elif abs(c)==inf:
        if c>0: pos=True
        else: neg=True
    elif c!=0:
        fc,ec=split(c,-126); t.append((fc,ec))
    if nan or (pos and neg): return float('nan')
    if pos: return inf
    if neg: return -inf
    if not t: return 0.0
    emax=max(e for _,e in t); g=emax-25
    S=sum(trunc(v*Fraction(2)**(-g)) for v,_ in t)
    return rz(S,g)
def rz(S,g):
    if S==0: return 0.0
    neg=S<0; mag=abs(S); top=mag.bit_length()-1+g
    lsb=max(top,-126)-23
    r=mag; at=g
    if lsb>g: r=mag>>(lsb-g); at=lsb
    v=Fraction(r)*Fraction(2)**at
    try: f=float(v)
    except OverflowError: f=float('inf')
    return -f if neg else f
def oldrule(a,b,c,ea,eb):
    inf=float('inf'); nan=False;pos=neg=False;s=Fraction(0)
    for x,y in list(zip(a,b))+[(c,1.0)]:
        if x!=x or y!=y: nan=True;continue
        if abs(x)==inf or abs(y)==inf:
            if x==0 or y==0: nan=True
            elif (x<0)!=(y<0): neg=True
            else: pos=True
            continue
        s+=Fraction(x)*Fraction(y)
    if nan or (pos and neg): return float('nan')
    if pos: return inf
    if neg: return -inf
    if s==0: return 0.0
    m=abs(s); e=m.numerator.bit_length()-m.denominator.bit_length()
    if Fraction(2)**e>m: e-=1
    e=max(e,-126); g=Fraction(2)**(e-23)
    v=trunc(m/g)*g
    try: f=float(v)
    except OverflowError: f=float('inf')
    return -f if s<0 else f
def run(fa,fb,rule):
    h_in=[((i*2654435761)&M32)^(((i>>3)*40503)&M32) for i in range(352)]
    out=[]
    for l in range(32):
        g=l>>2;t=l&3
        a0,a1,a2,a3=h_in[l],h_in[l+32],h_in[l+64],h_in[l+96]; b0,b1=h_in[l+128],h_in[l+160]
        cm={}
        # D[row][col]
        def Aval(row,k):
            lane=(row%8)*4+(k%16)//4; reg=(0 if row<8 else 1)+(0 if k<16 else 2)
            w=[h_in[lane],h_in[lane+32],h_in[lane+64],h_in[lane+96]]
            # reg order: a0 row g k<16; a1 row g+8 k<16; a2 row g k>=16; a3 row g+8 k>=16
            return (w[reg]>>(8*(k%4)))&0xff
        def Bval(k,col):
            lane=col*4+(k%16)//4; reg=0 if k<16 else 1
            w=[h_in[lane+128],h_in[lane+160]]
            return (w[reg]>>(8*(k%4)))&0xff
        def Cval(row,col):
            lane=(row%8)*4+col//2; j=(0 if row<8 else 2)+(col%2)
            return [0.5*lane,1.0,-2.0,0.25][j]
        ds=[]
        for j,(row,col) in enumerate([(g,2*t),(g,2*t+1),(g+8,2*t),(g+8,2*t+1)]):
            a=[dec(Aval(row,k),fa) for k in range(32)]; b=[dec(Bval(k,col),fb) for k in range(32)]
            d=rule(a,b,Cval(row,col),-14 if fa else -6,-14 if fb else -6)
            bits=0x7fffffff if d!=d else struct.unpack("<I",struct.pack("<f",d))[0]
            ds.append(bits)
        h=2166136261
        for v in ds: h=((h^v)*16777619)&M32
        out.append(h)
    f=1469598103934665603
    for v in out: f=((f^v)*1099511628211)&0xffffffffffffffff
    return "%016x"%f
for name,fa,fb,card in (("e4m3_e4m3",0,0,"8d9a7e1d4432ae36"),("e5m2_e4m3",1,0,"85a31f0bd72bcef6")):
    print(name,"card",card,"old",run(fa,fb,oldrule),"new",run(fa,fb,newrule))
