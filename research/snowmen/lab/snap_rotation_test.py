"""Offline sensitivity experiment only. Never save a calibration or command motion."""
from snaptest import *
from scipy.spatial.transform import Rotation as R
ref=np.array([[21,114,0],[-24,114,0],[22,-111,0],[-23,-111,0]],float)
for p in sorted((s/'runs').glob('snapshot-1797684*'))[:2]:
 obs=np.load(p/'obs.npz'); cams=[];print(p.name)
 for k in ['wrist','shoulder_down','left','right']:
  a=cv.imread(str(p/(k+'.png')));cams.append(v.View(k,a[:,:,::-1].copy(),dict(K=obs['K'+k],T_base_camera=v.TABLE@obs[k])))
 cam=cams[-1]; uv=cam.uv(ref);g=cv.cvtColor(cam.im,cv.COLOR_RGB2GRAY).astype('f')
 # Local search for dark screw centres in the same neighbourhood of vertical shift.
 points=[]
 for x,y in uv:
  x0,y0=round(x),round(y+27);patch=g[y0-9:y0+10,x0-10:x0+11];response=cv.GaussianBlur(patch,(0,0),3)-cv.GaussianBlur(patch,(0,0),1.2)
  j,i=np.unravel_index(response[2:-2,2:-2].argmax(),(15,17));points.append([x0+i-8,y0+j-7])
 print('offsets px',np.round(np.array(points)-uv,1))
 rays=cv.undistortPoints(np.asarray(points,dtype=float),cam.K,cam.D).reshape(-1,2)
 r=R.align_vectors(v.unit(ref-cam.c),v.unit(np.c_[rays,np.ones(4)]))[0];r0=cam.r.copy();cam.r=r.as_matrix();print('angle',np.linalg.norm((R.from_matrix(r0).inv()*r).as_rotvec(degrees=True)),'base pixel residual',cam.uv(np.array([238,-53,24]))-np.array([711.,395.3]))
 print('base fit',v.fit([cam],np.array([238,-53,24.]),['base'],True))
 print(v.find(cams));b=agent.Builder(None);print(b.scan(cams));b.planner.guard.close()
