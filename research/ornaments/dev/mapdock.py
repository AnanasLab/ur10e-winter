from coupler import *
for w,s in [(0.055,65),(0.07,72),(.09,76)]:
 g=offset(w)+Z*.017;v=w+.022;top=np.array([-.27,-.012,.596]); cups=list(sites(top));
 print(w,"ideal",s)
 for i in [0,1,2,7,8,9,10,12,13,14]:
  cup=cups[i];phi=np.arctan2(*(cup-top)[1::-1]);print(i,end=" ")
  for b in np.arange(53,84,5):
   beta=np.deg2rad(b);delta=np.deg2rad(b-s)
   ds=np.arange(-60,61,5);d=direction(phi+np.deg2rad(ds));sh=[]
   for f in [1,-1]:
    R=grasp(-f*np.cross(Z,d),-np.cos(beta)*Z-np.sin(beta)*d);end=cup-R@g-(np.sin(delta)*d+np.cos(delta)*Z)*(w/2+.00788)-Z*.001
    e,h=ik(np.vstack([end,end+d*.106]),np.vstack([R,R])).reshape(2,-1,6)
    jj=[]
    for j in np.nonzero(valid(e)&valid(h))[0]:
     if blocked(e[j],w,e[j],v) or blocked(h[j],v,e[j],v):continue
     jj.append(ds[j])
    if jj:sh.append(("+" if f>0 else "-")+str(min(jj))+":"+str(max(jj)))
   if sh:print(str(b)+"/"+",".join(sh),end=" ",flush=True)
  print()
