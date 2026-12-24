from snaptest import *
import json
ch=json.load(open(Path.home()/'chess-play/current/live/cameras.json'))
for cam in cams[2:]:
 cfg=ch[cam.key];K=np.array(cfg['K']); D=np.ravel(cfg['D']);K[:2,2]=np.array(cfg['size'])-1-K[:2,2];D[2:4]*=-1;print(cam.key,'K and D after rotation',abs(K-cam.K).max(),abs(cam.D-D).max())
for p in sorted((s/'runs').glob('snapshot-1797684*'))[:2]:
 obs=np.load(p/'obs.npz'); cams=[];print(p.name)
 for k in ['wrist','shoulder_down','left','right']:
  a=cv.imread(str(p/(k+'.png')));cams.append(v.View(k,a[:,:,::-1].copy(),dict(K=obs['K'+k],T_base_camera=v.TABLE@obs[k])))
 xx=agent.Builder(None);a=xx.scan(cams[:3]);print('3 views',a);xx.planner.guard.close();xx.planner=plan.Planner(True);print('strict',xx.choose(a));xx.planner.guard.close()
 for cam in cams:
  y,x=np.mgrid[200:-200:-.5,202:-202:-.5];pts=np.stack((x,y,np.zeros_like(x)),axis=2).astype('f');im=cam.grid(pts)[:,:,::-1].copy()
  m=cv.cvtColor(im,cv.COLOR_BGR2GRAY).astype(np.float32)
  for x0,y0 in [(22,115),(-24,115),(22,-115),(-24,-115)]:
   cx,cy=(x0-67,y0-25) if cam.key=='right' else (x0,y0)
   yc,xc=round(400-cy*2),round(404-cx*2);roi=m[yc-26:yc+27,xc-26:xc+27];d=cv.GaussianBlur(roi,(0,0),7)-cv.GaussianBlur(roi,(0,0),3.7);yy,xx=np.unravel_index(d[4:-4,4:-4].argmax(),(45,45));u,w=xc+xx-22,yc+yy-22;print(cam.key,(x0,y0),'->',((404-u)/2,(400-w)/2),round(d[yy+4,xx+4],1),end='; ')
   cv.circle(im,(u,w),14,(5,180,255),2)
  print();ims.append(im[90:710,150:690])
 cv.imwrite(str(p/'screws.jpg'),np.hstack(ims[-4:]))
