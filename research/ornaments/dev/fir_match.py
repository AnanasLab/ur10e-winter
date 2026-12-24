import numpy as np, cv2
from rig import extrinsics,profile
from sorbonne_control.control import HOME
from motion import TABLE
from pathlib import Path
cam=[]
for k in ('left','right'):
 cfg=profile()[k];T=np.linalg.solve(TABLE,extrinsics(HOME[:6],k));P=(np.array(cfg['K'])*np.array([[.625],[.625],[1]]))@np.linalg.inv(T)[:3];cam.append(P)
 print(k,T[:3,3]);
 for z in [0,.45,.5,.55,.596,.64]:
  x=P@[-.272,-.012,z,1];print(z,(x[:2]/x[2]).round(2))
def match(l,r):
 p=cv2.triangulatePoints(*cam,np.float64(l)[:,None],np.float64(r)[:,None]).ravel();p/=p[-1]; print('xyz',p[:3].round(4), 'reprojection',[(q[:2]/q[2]).round(1) for q in (cam[0]@p,cam[1]@p)])
match([410,101],[419,124])
