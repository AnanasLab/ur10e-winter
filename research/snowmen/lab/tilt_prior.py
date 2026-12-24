"""Study support heights and silhouettes at ambiguous base polarities."""
from vis import *
import vision
from light import lights
from collections import Counter

def try_grid(loaders,mode="normal"):
 cnt=Counter()
 for i in loaders:
    cams,lab=load(i);lights(cams,mode)
    for pc in find(cams):
        c=np.r_[pc[:2],26.]
        f,x,r=min(lab,key=lambda t:np.linalg.norm(t[1]-c))
        if f!="base" or abs(r[2,2])>.94 or np.linalg.norm(c-x)>34:continue
        ps=patches(cams,c)
        if not ps:continue
        a=Fit(ps); rr,h,prior=bank(f,False);d,z=a.solve(f,rr,h,prior,True)
        tr=np.arccos(r[2,2])/DEG
        best=d.argmin();axis=r[:,2];dot=rr[:,:,2]@axis
        ii=np.flatnonzero(dot>.9); jj=np.flatnonzero(dot<-.9)
        if min(len(ii),len(jj))==0:continue
        i1=ii[d[ii].argmin()];i2=jj[d[jj].argmin()]; m=d[i2]-d[i1]
        cnt["rev" if dot[best]<0 else "ok" if dot[best]>.9 else "off"]+=1
        if dot[best]<.9 or m<.04:print(f"{i:8} {x[:2].round(1)} tilt {tr:.0f} → {np.arccos(rr[best,2,2])/DEG:.0f} err {d[best]:.2f} Δ {m:.3f}")
 print(mode,cnt)

if __name__=="__main__":
 for mode in ["normal","dim","warm","soft"]:
    try_grid(list(range(16)),mode)
