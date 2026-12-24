from edge import *
for j in [0,1,2,7,8,12,13,9,10,11,14,15]:
 top=np.array([-.27,-.012,.596]);cup=list(sites(top))[j];far=j in [9,10,11,14,15]; phi=np.rad2deg(np.arctan2(*(cup-top)[1::-1]));phi+=360*(phi< -30)
 for w in [.055,.08]:
  eye=cap(w,73,offset(w)+Z*.017); v=w+.025;start=NORTH if far else INSPECT;back=NORTH if far else rest
  Y,B=np.array([(yaw,b) for yaw in (range(90,119,2) if far else range(-4,39,2)) for b in [69,65,73,61,57,77]]).T
  beta=np.deg2rad(B)[:,None];u=direction(np.deg2rad(Y));d=direction(np.deg2rad(Y+24*(phi>155)))
  R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
  goal=cup-R@eye-Z*.00075; q,h=ik(np.vstack([goal,goal+d*.125]),np.vstack([R,R])).reshape(2,-1,6)
  good=valid(q)&valid(h)&(np.max(abs(q-h),1)<2.2); feas=[]
  for i in np.where(good)[0]:
   if blocked(q[i],w,q[i],v) or blocked(h[i],v,q[i],v) or blocked(h[i],v,back,v): continue
   feas.append((Y[i],B[i],not blocked(start,w,h[i],w)))
  print(j,round(phi),w,'routes',len(feas),'direct',sum(int(d) for a,b,d in feas),'yaw',str(sorted(set(int(a) for a,b,d in feas))),'beta',str(sorted(set(int(b) for a,b,d in feas))))
