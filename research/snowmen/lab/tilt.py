import sys,os
sys.path.insert(0,os.environ['S']+'/project')
from arm import *
from collections import Counter
g=Guard();np.set_printoptions(precision=2,suppress=True)
for tilt in [0,20,40,50,60,70,80]:
 a=tilt*DEG; ph=np.arange(0,360,15)*DEG
 def rot(phi,b):return rz(phi)@ry(a)@frame(Y*b,-Z)
 p=np.array([[x,y,32] for y in [190,0,-190] for x in [-490,-250,0,250,490]])
 rot=np.array([rot(phi,b) for phi in ph for b in [1,-1]])
 pp=np.repeat(p,len(rot),0);rr=np.tile(rot,(len(p),1,1));pp=tool(pp,rr,-1)
 q=ik(pp,rr); q2=ik(pp+Z*135,rr,np.where(np.isfinite(q),q,Q0))
 why=[g.path(target(u,.062),target(v,.062)) if np.all(np.isfinite([u,v])) else "IK" for u,v in zip(q,q2)]
 print('tilt',tilt,Counter(why).most_common(4))
 ok=np.array([not x for x in why]).reshape(len(p),-1,2).any(2)
 for i in range(0,len(p),5):print(' '.join(''.join('o' if x else '-' for x in y) for y in ok[i:i+5]))
 if not tilt:print(q[::len(rot)])
