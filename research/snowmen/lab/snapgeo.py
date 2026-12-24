from snaptest import *
for cam in cams:
 print(cam.key,cam.c.round(1),cam.K,cam.D.round(5),cam.im.shape)
 y,x=np.mgrid[200:-200:-.5,202:-202:-.5];pts=np.stack((x,y,np.zeros_like(x)),axis=2).astype('f');im=cam.grid(pts)[:,:,::-1].copy();ims.append(im)
 for x0 in range(-200,201,50):
  u=(202-x0)*2;cv.line(im,(u,0),(u,800),(70,210,210),1);cv.putText(im,str(x0),(u+3,40),0,.55,(0,0,0),2)
 for y0 in range(-150,151,50):
  j=(200-y0)*2;cv.line(im,(0,j),(808,j),(70,210,210),1);cv.putText(im,str(y0),(15,j-3),0,.55,(30,30,30),2)
cv.imwrite(str(p/'zero.jpg'),np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))
for cam in cams:
 for t in [[238,-53,24],[57,-13,23.5],[-58,-11,28.2]]:
  print(cam.key,t,cam.uv(np.asarray(t)).round(2))
  if t[0]>100:
   patch=v.Patch(cam,np.array(t,float));print('base fit',v.fit([cam],np.array(t,float),['base'],True))
print('3 views:')
x=agent.Builder(None);print(v.find(cams[:3]),x.scan(cams[:3]));x.planner.guard.close()
