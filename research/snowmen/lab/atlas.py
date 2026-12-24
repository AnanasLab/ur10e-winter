from vis import *
from plan import *
from arm import TABLE
from collections import Counter
g=Guard()
for xy in [(-550,-227),(0,-210),(-290,0),(0,0),(225,10),(460,0),(420,158),(-250,215)]:
 print(xy)
 ang=np.arange(0,360,15)*DEG
 for tilt in (0,15,32,45,54,60,65,68,72,76):
    n=np.repeat(ang,2);r=rz(n)@ry(-tilt*DEG)@np.tile([frame(Y,-Z),frame(-Y,-Z)],(len(ang),1,1))
    p=tool(np.array([*xy,28]),r,1);q=ik(p,r);qh=ik(p+157*Z,r);s=np.full(len(p),0,int)
    for i in np.flatnonzero(np.isfinite(q+qh).all(1)):
        v,x,h=[target(a,.09) for a in [Q0,q[i],qh[i]]]
        if g.path(x,x) or g.path(x,h) or g.path(v,h):continue
        s[i]=1+i%2
    print(tilt, "".join(".AB*"[i] for i in s.reshape(-1,2).sum(1)))
