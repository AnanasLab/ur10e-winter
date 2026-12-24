"""Nominal two-pose arm checks with feedback quantisation on saved development geometry."""
import sys
sys.path.insert(0,'dev/clearance')
from standstudy import evaluate
from hang import *
from magnets import sites
from margins import feedback,pos
from dynamics import at_speed
from sorbonne_control.control import Guard
from collections import Counter
import motion

latency=[]; routes=Counter(); bad=Counter(); checked=Counter(); skips=Counter()
guard=Guard(stand_margin=.005,self_margin=.007,tcp_limit=.08)
for w in [.045,.055,.065,.075,.085,.095]:
  g=centre_offset(w);eye=cap(w,73,g);arr=[];times=[]
  for x in [-.291,-.27,-.252]:
   t=np.array([x,-.012,.596]);su=''
   for idx,p in enumerate(sites(t)):
    if idx in [3,4,5,6]:continue
    plan,dt=evaluate(contact(INSPECT,[(p,1.2)],t,w,eye));su+=('.' if plan else 'X');times+=dt
    if plan:
       target,bridge,path=plan
       qs=[INSPECT,*bridge,*path,*(bridge[::-1] or [rest])]; split=1+len(bridge)+6
       assert safe(qs,[w]*split+[w+.025]*(len(qs)-split))
       if bridge and abs(path[0][5]-bridge[-1][5])>1.1:
           mid=(path[0]+bridge[-1])*.5
           assert safe([bridge[-1],mid,path[0]],[w]*3)
           qs.insert(len(bridge)+1,mid);split+=1
       routes[idx]+=1
       if x!=-.27:continue
       for j,(a,b) in enumerate(zip(qs,qs[1:])):
           u=pos(w-.00112) if j+1<split else pos(w+.025)
           start=feedback(a,u);end=feedback(b,u)
           if max(abs(a-b))<.0005:
               if guard.path(feedback(b,pos(w-.00112)),feedback(b,pos(w+.025))):bad['opening']+=1
               continue
           base,tcp,reps,over,arm,br=at_speed(guard,start,end);checked['translation']+=1
           if arm or br:bad[(arm,br)]+=1;print('problem',idx,w,j,arm,br,round(over,5))
    else:skips[idx]+=1
   arr.append(su)
  latency+=times
  print('by width',w,'max ms',round(max(times)),*arr,flush=True)
for i in [rest,EAST]:
  for v in np.arange(.045,.141,.005):
   ok=not blocked(i,.075,i,min(v,.14));assert ok,(i,v)
print('all stationary width changes valid, route counts',routes, 'ms percentiles',np.round(np.percentile(latency,[50,90,99,100]),1))
print('total routes',sum(routes.values()),'no route',skips,'checked',checked,'issues',bad)
