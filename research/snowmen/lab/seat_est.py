"""Use recorded Isaac RGB-D-free views; pair known assemblies with lifts/drops."""
from vis import *
import standing_view as st
import vision
import inspect
from errors import entries
from collections import Counter
src=inspect.getsource(vision.check)
ns=vision.__dict__.copy();exec(src[:src.index("    delta=")]+"    return equations",ns)

def cases():
 for i in range(12):
    cams,l=st.load(i)
    for j in (2,5,8,10,12):
        f,c,r=l[j];t=np.r_[l[j-1][1][:2],HEIGHT[f]+(44 if f=="scarf" else 86)];y=np.linalg.norm(c-t)<1.6 and r[2,2]>.99
        yield f"st{i}_{j}",y,cams,f,t,rz(np.arctan2(r[1,0],r[0,0]))
 for tag in ["a","b"]:
    for rec in entries(tag):
        if rec["ins"] and rec["cmd"][0].startswith("seat"):
            a,b,k=rec["src"].split("/");f=rec["f"];t=np.r_[rec["goal"],HEIGHT[f]+(44 if f=="scarf" else 86)]
            csrc=f"{a}/{b}/{int(k)+1}"
            if not (Path(S)/"runs"/csrc/"label.npz").exists():continue
            v,l=load(csrc)
            if not any(z==f for z,p,r in l):continue
            _,c,r=min([(z,p,r) for z,p,r in l if z==f],key=lambda x:np.linalg.norm(x[1]-t))
            yield rec["src"],np.linalg.norm(c-t)<2 and r[2,2]>.99,v,f,t,rz(rec["angle"]*DEG)

def data():
 for id,y,v,f,t,r in cases():
    e=ns["check"](v,f,t,r)
    if not e:
        print(id,"missing",y);continue
    a=np.vstack(e);A=a[:,:3];b=a[:,3];s=a[:,4]
    yield id,y,f,A,b,s,e

def measure(A,b,s,scales,reg):
 delta=np.zeros(3)
 for scale in scales:
    weights=s/(1+((b-A@delta)*s/scale)**2)
    delta=np.linalg.solve((A.T*weights)@A+np.eye(3)*reg,A.T@(weights*b))
 return delta,np.mean(abs(b-A@delta)*s<2.1)

if __name__=="__main__":
 rows=list(data());print(Counter(y for _,y,*_ in rows))
 for id,y,f,A,b,s,e in rows:
    d,r=measure(A,b,s,[8,4,2,1.5],.1);d2,r2=measure(A,b,s,[2.5,1.4,1.2],.4)
    if not y or np.linalg.norm(d)>1.8 or r<.75:
        print(f"{id:8} {f:9} {int(y)} fit {r:.2f} {str(d.round(1)):18} → {r2:.2f} {str(d2.round(1)):18} z0 {np.mean(abs(b*s)<2.1):.2f}",[round(float(np.mean(abs(a[:,3]*a[:,4])<2.1)),2) for a in e])
