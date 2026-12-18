import sys, math; sys.path.insert(0,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "mfma-models"))
import model_ref as M
from fractions import Fraction as F
def run(vec,res,K,show=12):
    V=[l for l in open(vec) if l.strip()]; R=[l.strip() for l in open(res) if l.strip()]
    miss=0; n=0
    for i,(l,r) in enumerate(zip(V,R)):
        p=l.replace('|',' ').split(); a=[M.decode('b',int(x,16)) for x in p[:K]]; b=[M.decode('b',int(x,16)) for x in p[K:2*K]]; c=M.f32val(int(p[2*K],16))
        d=M.model_dot('cdna3','b','b',a,b,c); g=M.f32bits(d) if d==d else 0x7fc00000; want=int(r,16)
        wn=(want&0x7f800000)==0x7f800000 and (want&0x7fffff)
        n+=1
        if g==want or (d!=d and wn): continue
        miss+=1
        if miss<=show:
            ps=[x*y for x,y in zip(a,b)]
            big=[("%+.2e"%q) for q in ps if abs(q)>=2**100 or q!=q]
            print(i+1,"model %08x card %08x"%(g,want),"c=%08x"%int(p[2*K],16),"big products",big, "nonfinite in" , any(x!=x or abs(x)==math.inf for x in a+b))
    print(vec,"miss",miss,"of",n)
if __name__=="__main__": run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
