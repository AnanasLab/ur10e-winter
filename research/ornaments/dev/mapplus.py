from alt import *
import sys
for w in [.055,.08]:
 top=np.array([-.27,-.012,.596]);eye=cap(w,73,offset(w)+Z*.017)
 for i in [3,4,5,6,11,15,2]:
  cup=list(sites(top))[i];alpha=np.arctan2(*(cup-top)[1::-1]); yaws,betas,rolls=np.mgrid[-84:85:4,49:84:4,-24:25:6].reshape(3,-1)
  u=direction(np.deg2rad(yaws)+alpha);b=np.deg2rad(betas)[:,None]
  R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u)@Rotation.from_rotvec(np.deg2rad(rolls)[:,None]*Z).as_matrix();p=cup-R@eye-Z*.00075
  for k in [0,2,1,3,4,5,6,7]:
   q,h=alt(np.vstack([p,p+.073*u]),np.vstack([R,R]),k).reshape(2,-1,6)
   good=valid(q)&valid(h)&(np.max(abs(q-h),1)<2.2); c=abs(yaws)*.7+abs(betas-70)+abs(rolls)
   for j in np.argsort(c):
    if not good[j] or blocked(q[j],w,q[j],w+.021) or blocked(h[j],w+.021,q[j],w+.021):continue
    print(w,i,k, 'yaw',round(np.rad2deg(alpha)+yaws[j]),betas[j],'roll',rolls[j],h[j].round(2), 'from', [blocked(a,w,h[j],w) or 'ok' for a in [INSPECT,rest,NORTH]]);break
  print('done',i)
