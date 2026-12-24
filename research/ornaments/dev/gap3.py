from checkarch import *
for x in [-.27,-.294,-.25]:
 top=np.array([x,-.012,.596]); cups=np.array(list(sites(top)));p=cups[3];
 for w in [.045,.055,.065,.075,.08,.09]:
  g=offset(w)+Z*.017; eye=cap(w,73,g);found=[]
  for yaw,b in [(y,th) for th in [69,65,73,61] for y in [-8,-6,-10,-12,-14,-16,-4]]:
   u=direction(np.deg2rad(yaw));B=np.deg2rad(b);R=grasp(-np.cross(Z,u),-np.cos(B)*Z-np.sin(B)*u)
   dest=p-R@eye-Z*.00065; path=dock(rest,dest,u,u,R,w);v=w+.025
   if path is None or blocked(path[-1],v,rest,v):continue
   q=np.array(path[:6]+path[7:]);a,pad=check(3,w,top,q)
   U=np.concatenate([np.linspace(u,v,17) for u,v in zip([rest,*path],[*path,rest])]);A=fk(U)[0];C=A[:,:,3]+A[:,:,:3]@g;
   branch=np.vstack([np.asarray([t[1] for t in boughs(None)])+(top-[0,0,.596]),cups+Z*.03]);
   center=min(np.linalg.norm(C[:102]-cups[2],axis=1)-w/2-.009);
   found.append((yaw,b,a[1],pad[1],round(center*1000),pad[2]));
  print(x,w,'n',len(found),'yaw,b,ball+pad to branch, ball+pad to hook',found[:3]);
