from data import *
from vision import *
from motion import *
from magnets import *
from spheres import *
picks=[[],[]]
for i in range(17,29):
 o,R,S=read(i); rig=cameras(o);print(i)
 for k,T in R.items():
  if not k.startswith("ball"):continue
  p=T[:3,3];r=p[2];w=r*2; a=np.arctan2(*T[1::-1,2]); phi,s,dist=pole(rig,p);theta=slant(r);d=direction(a)
  print(k[-1],"%.1f %4.0f %3d %4d %.2f"%(r*1e3,np.rad2deg(a),p[0]*1000,p[1]*1000,s),end=" ")
  beta=np.deg2rad(np.arange(50,101,5))[:,None]; alpha=np.pi-beta-theta
  for flip in [1,-1]:
   z=-np.cos(alpha)*Z-np.sin(alpha)*d
   rot=grasp(np.broadcast_to(np.cross(Z,d)*flip,z.shape),z)
   pp=p-rot@(offset(w)+Z*.018)
   q=ik(pp,rot);q1=ik(pp+.072*Z,rot);q2=ik(pp+.16*Z,rot)
   line="";bad={}
   for j,u in enumerate(q):
    if np.isnan(u).any():line+="?";continue
    if not valid(u):line+="x";continue
    err=blocked(u,w,u,w)
    if err:bad[str(err)]=bad.get(str(err),0)+1
    line+="!" if err else "." if safe([q1[j],q[j],q[j],q1[j],q2[j]],[w+.021,w+.021,w,w,w]) else "o"
   print(line,end=" "); picks[int(flip<0)].append(line)
  print()
print([[sum("." in line for line in pp),sum("." in line[:7] for line in pp)] for pp in picks],sum("." in a[:7]+b[:7] for a,b in zip(*picks)))
