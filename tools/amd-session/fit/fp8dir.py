import sys, math; sys.path.insert(0,"fit")
sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models"))
import ocp, model_ref as M
from fractions import Fraction as F
def loadx(path_v, path_r, fmt_a, fmt_b, K, emin_a, emin_b):
    V=[l for l in open(path_v) if l.strip()]; Rr=[l.strip() for l in open(path_r) if l.strip()]; rows=[]
    for i,(l,r) in enumerate(zip(V,Rr)):
        p=l.replace('|',' ').split(); a=[ocp.dec_ocp(fmt_a,int(x,16)) for x in p[:K]]; b=[ocp.dec_ocp(fmt_b,int(x,16)) for x in p[K:2*K]]; c=M.f32val(int(p[2*K],16))
        items=[]
        for j in range(K):
            if a[j]*b[j]!=0:
                ea=max(M.exp2floor(a[j]),emin_a); eb=max(M.exp2floor(b[j]),emin_b); items.append((j,F(a[j])*F(b[j]),ea+eb))
        rows.append((i,items,c,M.f32val(int(r,16)),[a[j]*b[j] for j in range(K)]))
    return rows
def rtz(x):
    if x==0: return 0.0
    e=max(math.floor(math.log2(abs(float(x)))) if abs(x)<F(2)**1000 else 0,-126)
    while F(2)**e>abs(x): e-=1
    while F(2)**(e+1)<=abs(x): e+=1
    e=max(e,-126); ulp=F(2)**(e-23); return float((1 if x>0 else -1)*math.floor(abs(x)/ulp)*ulp)
def evaluate(it, c, w, gs, final):
    groups={}
    for j,v,e in it: groups.setdefault(j//gs,[]).append((v,e))
    tot=F(c)
    for g,vs in groups.items():
        emax=max(e for _,e in vs); q=F(2)**(emax-w); tot+=sum((math.trunc(v/q)*q for v,_ in vs),F(0))
    return M.f32_round(tot) if final=='rne' else rtz(tot)
if __name__=="__main__":
    rows=loadx("kit/v/od15.txt","o350b/x/out/pd15.res",'e','e',32,-6,-6)
    for final in ('rne','rtz'):
        ok=sum(1 for i,it,c,want,_ in rows if want==want and evaluate(it,c,13,8,final)==want); print(final, ok, len(rows))
