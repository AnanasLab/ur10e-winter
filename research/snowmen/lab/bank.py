import numpy as np,os
from pathlib import Path
from scipy.spatial.transform import Rotation as R
S=Path(os.environ['S']); bank={}
deg=np.pi/180
for f,v in np.load(S/'lab/rest.npz').items():
 q=v[:,:3].copy();q/=np.linalg.norm(q,axis=1)[:,None]
 # Cluster the observed table normal in object coordinates.
 near=q@q.T>np.cos(deg*6); groups=[];avail=np.ones(len(v),bool)
 while avail.any():
    n=(near@avail.astype(int)).astype(int);n[~avail]=0
    i=n.argmax();mask=avail&near[i];avail[mask]=False
    a=np.median(v[mask],axis=0);u=a[:3]/np.linalg.norm(a[:3]);
    theta=np.arccos(np.clip(u[2],-1,1))/deg; gamma=np.arctan2(u[1],-u[0])/deg
    if theta>4 and (theta<150 or f not in ('base','scarf')):groups.append([theta,gamma,a[3],n[i]/len(v)])
 groups=np.asarray(groups)
 print(f,len(v),len(groups),np.round(groups[:6],3).tolist())
 if f=='base':groups=np.array([[a,0,np.median(v[abs(q[:,2]-np.cos(a*deg))<.09,3]),.14] for a in (62,71,86,103,128)])
 if f in ('base','scarf'):
    th=174 if f=='base' else 169.5
    groups=np.vstack([groups,[[th,g,29.8 if f=='base' else 26.1,.035] for g in np.arange(0,360,45)]])
 # Always include the flat bottom, even for shapes usually landing on their sides.
 bank[f]=groups[np.isfinite(groups).all(1)].round(3)
np.savez_compressed(S/'project/rest.npz',**bank)
