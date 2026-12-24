# Envelope checks on idealised geometry from Isaac logs.
from archclear import *
import json, inspect
from pathlib import Path
from sorbonne.winter import boughs
src=inspect.getsource(sweep).replace('return \'a%02d/b%02d\'%(yaw[i],b[i]), round(above*1000),round(below*1000),np.round(delta*1000).astype(int).tolist()', 'return q,yaw[i],b[i],C').replace('return \'failed\',0,0,[]','return None');exec(src)

def check(idx, w, top, q):
 c=np.array(list(sites(top)));dest=c[idx];near=np.delete(c,idx,axis=0); base=rest if idx>1 else INSPECT
 U=np.concatenate([np.linspace(u,v,17) for u,v in zip([base,*q[:6],*q[5:]],[*q[:6],*q[5:],rest])]); A=fk(U)[0];g=offset(w)+Z*.017;C=A[:,:,3]+A[:,:,:3]@g; n=6*17
 path=C[:n]; sphere_near=near-Z*.0555
 tip=dest-.0555*Z
 branch=np.vstack([np.asarray([t[1] for t in boughs(None)])+(top-[0,0,.596]),c+Z*.03]);
 cable=near+Z*.005
 pads=[];r=np.full((len(U),1),w*.5+.006);r[n:]+=.0125
 for a in [-1,1]:
  for s in [-.016,.00,.025,.055,.085]:pads.append(C+a*r*A[:,:,0]-s*A[:,:,2])
 pads=np.stack(pads)
 def clearance(P,A,S):
  rr=np.linalg.norm(P[...,None,:]-A,axis=-1)-S;idx=np.unravel_index(rr.argmin(),rr.shape);return round(1000*rr[idx]),idx
 def space(P,w):
  vals=[clearance(P,A,w+S) for A,S in [(sphere_near,.0475),(branch,.009),(cable,.009)]]
  return tuple(x[0] for x in vals)
 return space(path,w/2),space(pads,.012)
if __name__=='__main__':
 for x in [-.27,-.294,-.25]:
  for w in [.045,.065,.075,.09,.095]:
   eye=cap(w,73,offset(w)+Z*.017);levels=[.131,1,.65,.08,0,0,0,0,.32,.82,1];a=[]
   for idx in [0,1]:
    p=sweep(w,eye,x,idx,[18,22,14,26,10,30,6,34,38],levels)
    if p is None:continue
    q,y,b,_=p;a.append([int(y),int(b),*check(idx,w,np.array([x,-.012,.596]),q)])
   print(x,w,a)
