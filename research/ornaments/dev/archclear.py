from low_plan import *
from magnets import sites
from motion import INV

def sweep(w,eye,x,idx,yaws,levels):
 top=np.array([x,-.012,.596]);cups=np.array(list(sites(top)));p=cups[idx];
 sel=np.array([(yaw,b) for b in [69,65,73,61,77,57] for yaw in yaws]); yaw,b=sel.T;u=direction(np.deg2rad(yaw)); beta=np.deg2rad(b)[:,None];R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
 end=p-R@eye-Z*np.clip((.075-w)*.025,0,.00075); dist=np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]; z=np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]
 v=w+.025;g=offset(w)+Z*.017
 rise=np.maximum(0,(levels[0]+w/2)-(end+R@g)[:,2]); pos=end[:,None]+dist*u[:,None]+z*Z+rise[:,None,None]*np.array(levels[1:])[None,:,None]*Z
 Q=ik(pos.reshape(-1,3),np.repeat(R,10,0)).reshape(-1,10,6); passable=valid(Q).all(1)&(np.max(abs(Q[:,:-1]-Q[:,1:]),(1,2))<1.6)
 cost=.045*abs(b-69)+abs(yaw-(18 if idx==0 else 25))*.025+np.max(abs(Q[:,0]-INSPECT),axis=1)*.34
 for i in np.argsort(cost):
  if not passable[i]:continue
  q=Q[i]
  if not safe([INSPECT,*q[:6],*q[5:],rest],[w]*7+[v]*6):continue
  U=np.concatenate([np.linspace(u,v,17) for u,v in zip([INSPECT,*q[:6]],q[:6])]); A=fk(U)[0];C=A[:,:,3]+A[:,:,:3]@g
  free=np.array([[.107,-.045,.045],[.07,-.04,.045],[.063,0,.045],[.055,.097,.045],[.105,.091,.045]]);delta=np.linalg.norm(C[:,None]-free,axis=2).min(0)-w/2-.045
  near=cups[[7,8]]-.0555*Z; other=cups[1-idx]-.0555*Z; above=np.linalg.norm(C[:,None]-near,axis=2).min()-w/2-.0475;below=np.linalg.norm(C-other,axis=1).min()-w/2-.0475
  return 'a%02d/b%02d'%(yaw[i],b[i]), round(above*1000),round(below*1000),np.round(delta*1000).astype(int).tolist()
 return 'failed',0,0,[]

if __name__=='__main__':
 for x in [-.27,-.294,-.25]:
  for w in [.045,.065,.075,.09,.095]:
   eye=cap(w,73,offset(w)+Z*.017);levels=[.131,1,.65,.08,0,0,0,0,.32,.82,1]
   print(x,w,sweep(w,eye,x,0,[18,22,14,26,10,30,6,34,38],levels),sweep(w,eye,x,1,[22,18,14,26,10,30,6,34,38],levels))
