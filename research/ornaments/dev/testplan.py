from data import *
from vision import *
from planner import *
import time
for i in range(17,29):
 o,R,S=read(i); P=R["star"];p=P[:3,3]+Z*.108; a=np.arctan2(P[1,0],P[0,0])%np.pi;top=R["leader"][:3,3]+Z*.596
 t=time.monotonic();plan=star_plan(rest,p,a,top);cost=1000*(time.monotonic()-t)
 if plan is None: print(i,"fail",cost); continue
 q=np.array([q for q,w in plan]);r=fk(q)[0];print(i,round(cost,1),len(q),"tilt",np.round(r[0,:,2],2),"end",np.round(r[-1,:,2],2),"J6",np.round(q[[0,-1],5],2))
