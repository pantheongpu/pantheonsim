import sys; sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models")); sys.path.insert(0,"fit")
import model_ref as M, ocp, math
from fractions import Fraction as F
def load(n, fmt, K, vec="kit/v/od%d.txt", res="o350b/x/out/pd%d.res"):
    V=[l for l in open(vec % n) if l.strip()]; Rr=[l.strip() for l in open(res % n) if l.strip()]; rows=[]
    for i,(l,r) in enumerate(zip(V,Rr)):
        p=l.replace('|',' ').split(); a=[ocp.dec_ocp(fmt,int(x,16)) for x in p[:K]]; b=[ocp.dec_ocp(fmt,int(x,16)) for x in p[K:2*K]]; c=M.f32val(int(p[2*K],16))
        nz=[(j,F(a[j])*F(b[j])) for j in range(K) if a[j]*b[j]!=0]; s=sum((v for _,v in nz),F(c)); want=M.f32val(int(r,16)); rows.append((i,nz,c,s,want))
    return rows
def lg(x): return math.floor(math.log2(abs(float(x))))
if __name__=="__main__":
    rows=load(15,'e',32); stats={}
    for i,nz,c,s,want in rows:
        if want!=want or s==0: continue
        ulp=F(2)**(lg(s)-23); err=(F(want)-s)/ulp
        kind=("c" if c!=0 else "%dp"%len(nz))
        if err!=0:
            top=max(lg(v) for _,v in nz); 
            if c!=0: gap=top-lg(c)
            else: gap=top-min(lg(v) for _,v in nz)
            print(kind,"pos",[j for j,_ in nz],"gap(top-low)",gap,"top exp",top,"s exp",lg(s),"err_ulps %.2f"%float(err), "neg" if any(v<0 for _,v in nz) else "")
    n=sum(1 for _,nz,c,s,want in rows if want==want and s!=0 and F(want)!=s); print("inexact vs exact (not rounded either):",n,"of",len(rows))
