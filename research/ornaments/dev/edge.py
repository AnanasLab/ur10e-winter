from hang import *
from magnets import sites

def routes(cup,top,w,eye,i,ds=(.125,.09,.07)):
    phi=np.rad2deg(np.arctan2(*(cup-top)[1::-1]))%360
    far=i>5
    start=NORTH if far else rest
    Y,B,F,L=np.array([(yaw,b,f,l) for l in ds for yaw in range(90,119,2) if far for b in [69,65,73,61,57,77] for f in [0,20,40]] if far else [(yaw,b,f,l) for l in ds for yaw in range(-10,15,2) for b in [69,65,73,61,57] for f in [0,20,40]]).T
    beta=np.deg2rad(B)[:,None];u=direction(np.deg2rad(Y));d=direction(np.deg2rad(Y+F))
    R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    goal=cup-R@eye-Z*.00075; q,h=ik(np.vstack([goal,goal+d*L[:,None]]),np.vstack([R,R])).reshape(2,-1,6)
    v=w+.025;good=valid(q)&valid(h)&(np.max(abs(q-h),1)<2.2)
    cost=abs(Y-phi)*.27+abs(B-69)+abs(F-20)*.20-150*L+np.max(abs(h-start),axis=1)*1.4
    bb=[];fails={}
    for j in np.argsort(cost):
        if not good[j]:continue
        err=blocked(q[j],w,q[j],v) or blocked(h[j],v,q[j],v) or blocked(start,w,h[j],w) or blocked(h[j],v,start,v)
        if err:fails[err]=fails.get(err,0)+1;continue
        bb.append([Y[j],B[j],F[j],L[j],j]);
    if len(bb):
        show='; '.join(str([round(float(f),3) for f in e[:4]]) for e in bb[:2]);return len(bb),show,h[bb[0][-1]],'lengths',np.unique(np.array(bb)[:,3])
    return 'none',sorted(fails.items(),key=lambda x:-x[1])[:2]
if __name__=='__main__':
 for w in [.065,.045,.095]:
  for i in [2,11,15]:
   for x in [-.27,-.294,-.25]:
    top=np.array([x,-.012,.596]);eye=cap(w,73,offset(w)+Z*.017);cup=list(sites(top))[i]
    print(i,w,x,routes(cup,top,w,eye,i))
