from checkarch import *
def closest(w,q,x,idx):
 cups=np.array(list(sites(np.array([x,-.012,.596]))));p=cups[idx];
 U=np.concatenate([np.linspace(u,v,41) for u,v in zip(q[:3],q[1:3])]); A=fk(U)[0];g=offset(w)+Z*.017;C=A[:,:,3]+A[:,:,:3]@g
 dx=np.linalg.norm(C[:,:2]-p[:2],axis=1)-.009;dz=C[:,2]-p[2];rr=np.hypot(dx,dz)-w/2; j=rr.argmin();
 return round(1000*rr[j],1),round(1000*dx[j]),round(1000*dz[j])
for w in [.045,.055,.065,.075,.08,.085,.09,.095]:
 x=-.27;eye=cap(w,73,offset(w)+Z*.017);a=[]
 for mult in [.65,.55,.44,.37,.31,.25]:
  p=sweep(w,eye,x,0,[18,22,14,26,10,30,6,34,38],[.131,1,mult,0,0,0,0,0,.32,.82,1]);
  if p:a.append(closest(w,p[0],x,0)[0].item())
 print(w,a)
