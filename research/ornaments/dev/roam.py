from hang import *
for m in [[.92,-1.61,2.25,.78,.70,2.6],[.98,-1.65,2.22,.62,.65,2.4],[.88,-1.69,2.22,.7,.62,2.6],[.83,-1.65,2.22,.75,.66,2.4]]:
 m=np.array(m);print(m, fk(m)[0][0,:,3].round(2),blocked(rest,.10,m,.10));
 for x in [.21,.35,.47]:
  w=.065;p=np.array([x,.212,w/2]);a=AZ;d=direction(a);b=73;alpha=np.pi-np.deg2rad(b)-slant(p[2]);
  for f in [-1,1]:
   R=grasp(f*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d);q=ik(p-R@(offset(w)+Z*.017)+.155*Z,R)[0];
   print(x,f,blocked(q,w,m,w),fk(np.linspace(q,m,5))[0][:,:,3].round(2).ravel())
