from vis import *
from plan import *
pl=Planner();ts=time.monotonic()
for i in map(int,sys.argv[1:]):
 cams,lab=load(i);parts=[p for p in detect(cams) if p is not None];print('scene',i)
 base=next((p for p in parts if p.f=='base' and p.up),None)
 for p in parts:
    t=time.monotonic();m=pl.plan(p,parts,[],base if p.f!='base' and p.up else None)
    print('%.2f %.2f'%(time.monotonic()-t,times(m.q)[-1] if m else -1),m if m else p)
print('total',time.monotonic()-ts)
