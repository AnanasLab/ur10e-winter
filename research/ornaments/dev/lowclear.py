from data import *
from refcup import *
from hang import *
from magnets import sites
for j in [17,20,24,22]:
 o,R,_=read(j);vs=cameras(o);top=crown(vs);points=list(sites(top));pts=np.array(points);p=pts[3];cands=np.array([T[:3,3] for k,T in R.items() if k.startswith('noel')]);k=np.argmin(np.linalg.norm(cands-p,axis=1));ref=cands[k] if np.linalg.norm(cands[k]-p)<.04 else None
 for nm in ['east','north','outer']:
  views=cameras(read('view-%d-%s'%(j,nm))[0])[:2];loc={i:(a,s) for i,a,s in locate(views,top)}.get(3);print(j,nm,None if loc is None else (((loc[0]-ref)*1e3).round(1) if ref is not None else 'absent',loc[1].round(2)),end='; ')
 print()
top=np.array([-.27,-.012,.596]);pts=np.array(list(sites(top)));p=pts[3]
for w in [.045,.055,.07,.08]:
 g=offset(w)+Z*.017; eye=cap(w,73,g);v=w+.025
 for yaw in [-6,-10,-14]:
  u=direction(np.deg2rad(yaw));b=np.deg2rad(69 if w<.065 else 61);R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u)
  y=p-R@eye-Z*.00075;d=direction(np.deg2rad(yaw+(0 if yaw>-10 else 12)));path=dock(rest,y,u,d,R,w)
  if path is None or blocked(path[-1],v,rest,v):continue
  q=np.concatenate([np.linspace(rest,path[0],60)]+[np.linspace(a,b,21) for a,b in zip(path,path[1:])]);f=fk(q)[0];center=f[:,:,3]+f[:,:,:3]@g
  neighbor=pts[2];test=np.vstack([center+f[:,:,0]*k*(v+.01)/2-f[:,:,2]*r for k in [-1,1] for r in [-.016,.00,.025,.055,.085]])
  print('width',w,yaw,'ball to cup',np.round(np.linalg.norm(center-neighbor,axis=1).min(),3),'pad to cup',np.round(np.linalg.norm(test-neighbor,axis=1).min(),3),'pad to branch',np.round(np.linalg.norm(test-neighbor-.03*Z,axis=1).min(),3))
