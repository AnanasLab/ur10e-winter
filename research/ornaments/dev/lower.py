from edge import *
from collections import Counter

def routes(i,w,x):
 top=np.array([x,-.012,.596]);cup=list(sites(top))[i];eye=cap(w,73,offset(w)+Z*.017); v=w+.025;start=NORTH if i==6 else rest; phi=bearing(cup,top)
 Y,B,skew,L=np.mgrid[-16:11:2,53:75:4,-6:31:6,.07:.127:.0275].reshape(4,-1);Y+=90*(i==6)
 beta=np.deg2rad(B)[:,None];u=direction(np.deg2rad(Y));d=direction(np.deg2rad(Y+skew))
 R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
 goal=cup-R@eye-Z*.00075; q,h=ik(np.vstack([goal,goal+d*L[:,None]]),np.vstack([R,R])).reshape(2,-1,6)
 good=valid(q)&valid(h)&(np.max(abs(q-h),1)<2.2); feas=[];fail=Counter();c=abs(Y-phi)*.27+abs(B-69)+abs(skew-20)*.20-150*L+np.max(abs(h-start),axis=1)*1.4
 for j in np.argsort(c):
    if not good[j]:continue
    err=blocked(q[j],w,q[j],v) or blocked(h[j],v,q[j],v) or blocked(start,w,h[j],w) or blocked(h[j],v,start,v)
    if err:fail[err]+=1;continue
    feas.append([int(Y[j]),int(B[j]),int(skew[j]),round(float(L[j]),4)]);
    if len(feas)>8:break
 print(i,w,x,'routes',len(feas),'best',feas[:5], 'fail',fail.most_common(3),flush=True)
for w in [.055,.08,.045,.095]:
 for i in [3,6]:
  for x in [-.27,-.294,-.25]:routes(i,w,x)
