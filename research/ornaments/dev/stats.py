from data import *
from vision import *
from spheres import *
from magnets import *
from hang import *
from glob import glob
for name in sorted(glob("data/berries-*-*-starcheck.pkl")+glob("data/berries-*-*-check.pkl")):
 src=name[5:-4];arg=src.split("-")[1]
 o,R,_=read(src);v=cameras(o);ev=[evidence(c) for c in v]; pts=np.array([T[:3,3] for k,T in R.items() if k.startswith('ball') and T[0,3]>0]);names=[k for k,T in R.items() if k.startswith('ball') and T[0,3]>0]; s=score(ev,pts);found=spheres(ev,.24);print(src);P=np.array([p for p,_ in found]);
 for n,p,u in zip(names,pts,s):
    ds=np.linalg.norm(P-p,axis=1);j=ds.argmin();q,r=found[j];
    if ds[j]>.002 or r<.52 or arg in ['17','20']:
     print(n,(p*1e3).round(1),'near',round(ds[j]*1e3,1),round(r,2),'score',u.round(2),round(u.sum(),2))
