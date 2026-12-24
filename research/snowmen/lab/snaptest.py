import os,sys
from pathlib import Path
import numpy as np, cv2 as cv
s=Path(os.environ['S']);p=s/'runs/snapshot-1797684343311115329';sys.path.insert(0,str(s/os.getenv('PR','project')));import vision as v,agent,plan
cams=[];obs=np.load(p/'obs.npz');ims=[]
for k in ['wrist','shoulder_down','left','right']:
 a=cv.imread(str(p/(k+'.png')));cams.append(v.View(k,a[:,:,::-1].copy(),dict(K=obs['K'+k],T_base_camera=v.TABLE@obs[k])))
if __name__=='__main__':
 print(v.REST['scarf']);
 for cam in cams:
  y,x=np.mgrid[110:-140:-.5,300:-175:-.5];pts=np.stack((x,y,np.full_like(x,26)),axis=2).astype('f');im=cam.grid(pts)[:,:,::-1].copy();ims.append(im)
  for x0 in [-110,-90,-70,-60,-50,0,50]:
   t=np.array([x0,-15,26.]);q=v.Patch(cam,t);a=q.extract();print(cam.key,x0,round(float(np.median(q.g[:,-15:])),1),round(float(np.percentile(q.g[:,8:38],80)),1), (a.b.min().round(1),a.b.max().round(1)) if a else '-')
  for x0 in range(-150,301,50):
   u=(300-x0)*2;cv.line(im,(u,0),(u,500),(70,210,210),1);cv.putText(im,str(x0),(u+3,40),0,.55,(0,0,0),2)
  for y0 in range(-100,101,50):
   j=(110-y0)*2;cv.line(im,(0,j),(950,j),(70,210,210),1);cv.putText(im,str(y0),(15,j-3),0,.55,(30,30,30),2)
 cv.imwrite(str(p/'rect.jpg'),np.vstack(ims))
 for x0 in range(-100,-36,10):
  for y0 in [-20,-10,0]:
   t=np.array([x0,y0,26.]);ps=v.patches(cams,t);print(x0,y0,' '.join(a.key[:2] for a in ps),v.fit(cams,t),v.fit(cams,t,['scarf']))
