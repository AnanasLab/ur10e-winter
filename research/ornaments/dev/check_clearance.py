import sys
sys.path.insert(0,'dev/clearance')
from standstudy import *
import math
from motion import TABLE
from sorbonne_control.control import target
from pathlib import Path
if __name__=='__main__':
 stars,sphere=sample();study(stars,sphere,motion.check)
 print('near misses by phase at inspection & turn')
 g=motion.check
 for w in [.045,.055,.065,.075,.085,.095]:
  print('width',w)
  for name,q in [('rest',rest),('inspect',hang.INSPECT),('north',hang.NORTH),('east',hang.EAST)]:
   x=target(q,w);print(name,'min distances mm',np.round(np.asarray(g.inspect(x)) * 1000,1).tolist(),g.path(x,x))
 print('star plans perturbation sensitivity on saved ISAAC starting exposures')
 from dynamics import at_speed
 g2=Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)
 for i,p,a,top,cups in stars:
  plan,dt=evaluate(planner.star_plan(rest,p,a,top,cups));seq=[(rest,.064)]+plan+[(rest,.067)];tm=0;bad=[];longest=0
  for j,((q,w),(y,b)) in enumerate(zip(seq,seq[1:])):
   x=target(q,w); dest=target(y,w)
   if np.max(abs(q-y))<.0005:continue
   old,s,_,over,issue,brake=at_speed(g2,x,dest);tm+=s;longest=max(longest,s)
   if issue or brake:bad.append([j,issue,brake])
  print(i,'s',round(tm,2),'max',round(longest,2),'bad',bad)
