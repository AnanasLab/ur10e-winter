"""Reachable set for two star approach heights on an independent grid."""
import sys, time
sys.path.insert(0,'dev/clearance')
import planner, motion
from standstudy import evaluate
from stargrid import poses
import numpy as np
from collections import Counter
from dynamics import at_speed
from sorbonne_control.control import target

g=motion.Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)
results=[];times=[]; issues=Counter(); shifts=[]
for j,(p,a,top,cups) in enumerate(poses()):
    path,dt=evaluate(planner.star_plan(motion.rest,p,a,top,cups));times+=dt
    if path is None:
        print('fail',j,p.round(3),round(a,2));results.append('none');continue
    h=motion.fk(path[0][0])[0][0,:,3]+motion.fk(path[0][0])[0][0,:,:3]@motion.offset(.03)
    results.append('high' if h[2]-p[2]>.16 else 'low')
    tasks=[(motion.rest,.064)]+path+[(motion.rest,.067)]
    if j%9!=0 and results[-1]=='high':continue
    shifts.append(j)
    for i,((q,w),(y,b)) in enumerate(zip(tasks,tasks[1:])):
        if max(abs(q-y))<.0005:continue
        base,net,r,over,arm,br=at_speed(g,target(q,w),target(y,w))
        if arm or br:issues[(i,arm,br)]+=1
print('plans',Counter(results),'latency percentiles',np.percentile(times,[50,90,99,100]).round(2),'speed & margin checked',len(shifts),'issues',issues)
