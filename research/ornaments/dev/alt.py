import inspect
from hang import *
from magnets import sites
s=inspect.getsource(ik).replace('def ik(p,r):','def alt(p,r,k):').replace('    d=np.stack','    if k&1:a=a-np.pi+2*np.arcsin(.174/np.maximum(h,.175))\n    d=np.stack').replace('    s=dot(e,d)','    if k&2:b+=np.pi\n    s=dot(e,d)').replace('    q2=np.arctan','    if k&4:q3*=-1\n    q2=np.arctan').replace('b-q2-q3,np.arccos(dot(z,v).clip(-1,1)),np.arctan2(-dot(v,y),dot(v,x))','b-q2-q3,(-1 if k&2 else 1)*np.arccos(dot(z,v).clip(-1,1)),np.arctan2(-dot(v,y),dot(v,x))+(np.pi if k&2 else 0)')
exec(s)
if __name__=='__main__':
 top=np.array([-.27,-.012,.596]); w=.066; eye=cap(w,73,offset(w)+Z*.017)
 for i in [3,4,5,6,11,15,2,10,9,13]:
  cup=list(sites(top))[i];alpha=np.arctan2(*(cup-top)[1::-1]); yaws,betas=np.mgrid[-62:63:4,53:90:4].reshape(2,-1)
  u=direction(np.deg2rad(yaws)+alpha);b=np.deg2rad(betas)[:,None]
  R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u);p=cup-R@eye-Z*.00075
  for k in [0,2,1,3,4,5,6,7]:
   q,h=alt(np.vstack([p,p+.110*u]),np.vstack([R,R]),k).reshape(2,-1,6)
   good=valid(q)&valid(h)&(np.max(abs(q-h),1)<2.2); c=abs(yaws)*.8+abs(betas-70)
   for j in np.argsort(c):
    if not good[j] or blocked(q[j],w,q[j],w+.025) or blocked(h[j],w+.025,q[j],w+.025):continue
    print(i,k, 'yaw',round(np.rad2deg(alpha)+yaws[j]),betas[j],h[j].round(2), 'from', [blocked(a,w,h[j],w) or 'ok' for a in [INSPECT,rest,NORTH]]);break
  print('done',i)
