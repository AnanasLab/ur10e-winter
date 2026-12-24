import sys,time
import numpy as np
from sorbonne_control.control import Controller,target,gap
from sorbonne_control.scene import Scene
from sorbonne_control.transfer import props,position
from examples.transfer import waypoints
c=Controller()
s=Scene(sys.argv[1] if len(sys.argv)>1 else 'mujoco','off')
try:
    s.reset(props(),c)
    print('start',position(s.truth),flush=True)
    for i,(q,w) in enumerate(waypoints):
        goal=target(q,w)
        t0=time.monotonic()
        for j in range(330):
            x=c.x.copy()
            if s.pinched and goal[6]>x[6]:
                c.v[6]=0
                c.step(np.r_[goal[:6],x[6]])
            else:c.step(goal)
            s.advance(x,c)
            if i==2 and j%5==0 and j<70:
                print(j,round(gap(c.frames)*1e3,3),position(s.truth).round(5),s.contacts,round(sum(h['normal_N'] for h in s.truth['contacts'] if 'pad' in str(h['a'])+str(h['b'])),2))
            if j>8 and np.max(abs(c.x[:6]-q))<.00005 and max(abs(c.v))<.0001:break
            if c.why and max(abs(c.v))<.0001:break
        print(i,j,round((time.monotonic()-t0)*1000/(j+1),2),'ms',c.why,round(gap(c.frames)*1e3,3),'mm',position(s.truth).round(5),s.contacts,flush=True)
finally:s.close();c.close()
