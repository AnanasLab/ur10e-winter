from motion import *
from magnets import direction,slant,sites
import sys
YAW=-1.506
for w in [.045,.055,.070,.080,.095]:
 g=offset(w)+Z*.017;v=min(.14,w+.045); print("w",w)
 r=w/2
 beta=np.deg2rad(np.arange(45,101,5))[:,None]; alpha=np.pi-beta-slant(r); d=direction(YAW); z=-np.cos(alpha)*Z-np.sin(alpha)*d
 for f in [1,-1]:
  R=grasp(np.broadcast_to(np.cross(Z,d)*f,z.shape),z)
  for x,y in [[.216,.164],[.35,.2],[.52,.184],[.29,.031],[.199,-.05],[.45,-.08],[.5,-.225]]:
   pos=[x,y,r]-R@g
   q=ik(pos,R); q1=ik(pos+.13*Z,R); s="";bad={}
   for j,a in enumerate(q):
    err="*" if not valid(a) else "u" if not valid(q1[j]) else blocked(a,v,a,w) or ("p" if blocked(q1[j],v,a,v) else ".")
    s+=str(err)[0];bad[s[-1]]=err
   print(f,x,y,s, " ".join(str(bad[k])[:60] for k in bad if len(str(bad[k]))>1))
 if len(sys.argv)>1:continue
 top=np.array([-.27,-.012,.596]);angs=np.deg2rad(np.arange(-54,55,6));beta=np.deg2rad(np.arange(45,101,5));fs=[1,-1]
 B,A,F=np.broadcast_arrays(beta[:,None,None],angs[None,:,None],np.array(fs)[None,None,:]);B=B.ravel()[:,None];F=F.ravel()[:,None];A=A.ravel()
 for cup in sites(top):
  phi=np.arctan2(*(cup-top)[1::-1]);u=direction(phi+A); R=grasp(-F*np.cross(Z,u),-np.sin(B)*u-np.cos(B)*Z);end=cup-R@g-Z*(r+.008);q=ik(end,R); q1=ik(end+.142*u,R);good=(valid(q)&valid(q1)); acc=np.zeros(len(q),bool);bad={};
  for j in np.flatnonzero(good):
   x=blocked(q[j],w,q[j],w+.022) or blocked(q1[j],w,q[j],w);acc[j]=not x
   if x: bad[str(x)]=bad.get(str(x),0)+1
  print(round(cup[2],2),round(np.rad2deg(phi))," ".join("".join("." if a else "x" for a in b) for b in acc.reshape(len(beta),-1,2).any(1).T),sorted(bad.items(),key=lambda x:-x[1])[:1])
