"""Coverage test of the planner near the rectangular table boundaries."""
from starspace import *
import random

def poses(N=115):
 rng=np.random.default_rng(2781)
 for x in [.093,.224,.34,.47,.576]:
  for y in [-.185,-.15,-.11,0.,.175]:
   for a in [0,.38,.79,1.18,1.58,2.1,2.6]:
    p=np.array([x,y,.108]);top=np.array([-.27,-.012,.596]);yield p,a,top,[]
 for x,y,a,t in rng.uniform([.092,-.188,0,-.294],[.574,.189,np.pi,-.252],size=(N,4)):
    yield np.array([x,y,.108]),a,np.array([t,-.012,.596]),[]

if __name__=='__main__':
 failed=[]; hist=Counter();times=[]
 for i,s in enumerate(poses()):
  t=time.monotonic();plan=star_plan(rest,*s);dt=(time.monotonic()-t)*1e3;times.append(dt)
  if plan is not None:continue
  p,a,top,cups=s; xy=p[:2].round(3);h=np.round([*xy, a,top[0]],3).tolist();failed.append(h);
  print('fail',i,h,'ms',round(dt),flush=True)
 Path('dev/starfails.json').write_text(json.dumps(failed))
 print('n',len(times),'fail',len(failed),'ms',np.percentile(times,[50,90,95,99,100]).round(1),flush=True)
