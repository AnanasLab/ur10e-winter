import sys
sys.path.insert(0,'dev/spruce')
from planner import star_plan as latest, rest
from stargrid import poses
from check_next import evaluate
import numpy as np
from collections import Counter

times=[];c=Counter()
for p,a,top,cups in poses():
 q,dt=evaluate(latest(rest,p,a,top,cups));times.extend(dt)
 if q is None:
  why='separate' if p[0]>=.49 and p[1]<=-.10 else 'stop'
  print('no star route',p[:2].round(3),round(a,2),why)
  c[why]+=1
 else:c['route']+=1
print('all',c,'ms',np.round(np.percentile(times,[50,90,99,100]),1))
