from data import *
from vision import *
from motion import *
import time
start=time.monotonic()
for i in range(17,29):
 o,R,S=read(i); P=R["star"];p=P[:3,3]+Z*.108; a=np.arctan2(P[1,0],P[0,0])%np.pi;top=R["leader"][:3,3]+Z*.596
 angles=np.array([[a+i*np.pi,f,np.deg2rad(tilt)] for tilt in (0,20,35,50,65) for i in [0,1] for f in [1,-1]])
 d=direction(angles[:,0]);tilt=angles[:,2:3]
 rot=grasp(np.cross(Z,d)*angles[:,1:2],-np.sin(tilt)*d-np.cos(tilt)*Z)
 gp=rot@offset(.03)
 p1=ik(p-gp,rot); p2=ik(p+.18*Z-gp,rot);p3=ik(top+.19*Z-gp,rot)
 for j,pp in enumerate([p1,p2,p3]):
  print(i,j,"".join("X" if not valid(q) else "!" if blocked(q,.066,q,.066) else "." for q in pp),end=" ")
 if i==17:print("\n",p1.round(3),"\n",p3.round(3))
 print()
print(time.monotonic()-start)
