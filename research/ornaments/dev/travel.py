from coupler import *

def arc(q,h,w):
    p=np.linspace(q,h,17)
    pose=fk(p)[0]; xyz=pose[:,:,3]+pose[:,:,:3]@offset(w);print("seg",q.round(1),h.round(1),"guard",blocked(q,w,h,w),"xyz",np.round(xyz[::3]*1000).astype(int).tolist());
    for i in range(len(p)-1):
        x=blocked(p[i],w,p[i+1],w)
        if x:print(i,p[i].round(1),x);break

top=np.array([-.27,-.012,.596]); cups=list(sites(top));w=.07
p=np.array([.35,.22,w/2]); opts=list(pickups(rest,p,AZ,.025));g=opts[0][-1]
for b,f,q,v,_ in opts:
 if b!=72:continue
 for i,da in [(9,12),(12,30),(13,48),(14,-18),(10,-30)]:
  cup=cups[i];phi=np.arctan2(*(cup-top)[1::-1]);d=direction(phi+np.deg2rad(da));beta=np.deg2rad(b);R=grasp(-f*np.cross(Z,d),-np.cos(beta)*Z-np.sin(beta)*d);end=cup-R@g-Z*(w/2+.0084)
  e,h=ik(np.vstack([end,end+d*.125]),R)
  if valid(h) and valid(e) and not blocked(h,w+.022,e,w+.022):
   print("b f",b,f,"idx",i); arc(q[0],h,w);arc(rest,h,w)
