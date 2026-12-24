import sys,os,collections
sys.path.insert(0,'dev/fir_sync')
from hang import *
from magnets import sites
from check_bottom import evaluate

latency=[]; routes=collections.Counter(); blocks=[]
for w in [.045,.055,.065,.075,.085,.095]:
  g=offset(w)+Z*.017;eye=cap(w,73,g);arr=[];times=[]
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
       routes[idx]+=1
   arr.append(su)
  latency+=times
  print('by width',w,'max ms',round(max(times)),*arr)
for i in [rest,EAST]:
  for v in np.arange(.045,.141,.005):
   ok=not blocked(i,.075,i,v);assert ok,(i,v)
print('all stationary width changes valid, route counts',routes, 'ms percentiles',np.round(np.percentile(latency,[50,90,99,100]),1))
