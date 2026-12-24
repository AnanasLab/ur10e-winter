from data import *
from vision import *
for i in [17,19,27]:
 o,R,S=read(i); P=R["star"];p=P[:3,3]; a=np.arctan2(P[1,0],P[0,0]); v=direction(a); top=R["leader"][:3,3]+Z*.596
 for c in cameras(o):
  print(i,c.name,"star", c.project(p+Z*.108).round(2),"tree",c.project(top).round(2));
  line=np.arange(10)*np.pi/5;r=np.where(np.arange(10)%2,.44,1);ext=p+.108*Z+np.outer(.07886*r*np.sin(line),v)+np.outer(.093*r*np.cos(line),Z)
  for k,pts in [("star",np.vstack([ext,p,p+Z*.108])),("tree",np.stack([top,top+Z*.044]))]:
    x,off=c.crop(pts,54);x=x.copy();
    if not x.size:continue
    for u in c.project(pts)-off:cv2.circle(x,tuple(np.rint(u).astype(int)),1,(0,255,255),-1)
    cv2.imwrite(f"dev/{k}{i}{c.name}.png",cv2.resize(x[:,:,::-1],None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
