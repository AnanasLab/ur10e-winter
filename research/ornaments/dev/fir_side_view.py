import sys,os,fcntl,time,contextlib,pathlib
from pathlib import Path
import numpy as np, cv2
from rig import profile,extrinsics
from sorbonne_control.control import HOME
from vision import Camera,crown
sys.path.insert(0,str(Path.home()/'chess-play/current/live'))
from cameras import Feed,video_path,camera_service_idle
from camera_rig import DEVICES,BY_SERIAL,NATIVE_SIZES
names=['left','right']; out=Path('dev/fir-side');out.mkdir(exist_ok=True,mode=0o700)
feeds={}; cfg=profile(); images={}
with (Path.home()/'basketball/.policy.lock').open('rb') as guard:
 fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (Path('/run/user')/str(os.getuid())/'sorbonne-camera.sock').exists() and not camera_service_idle():sys.exit('Rig busy')
 try:
  for i in [1,0,2,3,4]:
   name=BY_SERIAL.get(DEVICES[i]['serial'],'shoulder_up')
   if name not in names:continue
   print(name,i,video_path(i),cfg[name]['parent']);assert np.allclose(extrinsics(HOME[:6],name), extrinsics(HOME[:6]+.2,name))
   feeds[name]=(i,Feed(i,NATIVE_SIZES.get(i,(1280,720)),15))
  end=time.monotonic()+9
  while not all(feeds[k][1].count>=16 for k in names) and time.monotonic()<end:time.sleep(.06)
  for k,(i,f) in feeds.items():
   assert f.frame is not None, f.error
   t,bgr=f.frame;print(k,'frames',f.count,round(time.monotonic()-t,3));images[k]=cv2.cvtColor(bgr[::-1,::-1] if i in (0,1) else bgr,cv2.COLOR_BGR2RGB)
 finally:
  for i,f in feeds.values():f.stop.set()
  for i,f in feeds.values():f.close()
views=[];crops=[]; tiles=[]
for k in names:
 cam=Camera(dict(images=images,frames={k:dict(K=cfg[k]['K'],T_base_camera=extrinsics(HOME[:6],k),capture=0)}),k);views.append(cam)
 c=cam.project(np.array([-.272,-.012,.616]));print(k,c)
 tile=cv2.resize(cam.rgb,(800,500),interpolation=cv2.INTER_AREA).copy();tiles.append(tile)
 x,y=np.rint(c).astype(int);crop=cam.rgb[max(0,y-180):y+185,max(0,x-260):x+260].copy();crops.append(crop);cv2.imwrite(str(out/(k+'.jpg')),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),[1,97])
print('crown:',crown(views))

cv2.imwrite(str(out/'table.jpg'),cv2.cvtColor(np.vstack(tiles),cv2.COLOR_RGB2BGR),[1,95])
