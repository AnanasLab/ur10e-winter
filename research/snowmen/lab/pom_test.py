"""Evaluate access to the last few heads from paired observation and protected workspace."""
from check_last import S, load, np, vision, agent,plan,arm,sys
from collections import Counter
from time import monotonic
for k in sys.argv[1:]:
 cams,lab=load(k);b=agent.Builder(None);b.towers=[c[:2] for f,c,r in lab if f=='base' and r[2,2]>.99 and any(ff=='scarf' and cc[2]>57 and np.linalg.norm(cc[:2]-c[:2])<5 and rr[2,2]>.99 for ff,cc,rr in lab)]
 ps=b.scan(cams);print(k,'protected',len(b.towers))
 for p in ps:
    if p.f not in vision.KEYS[2:]:continue
    sites=plan.staging(p,ps,b.towers);print('src',p,'sites',sites.tolist())
    for re in (False,True):
        p.retry=re;now=monotonic();m=b.plan(p,ps,b.towers);print('retry',re,'time',round(monotonic()-now,3),m)
        if m is None:
            cand=list(plan.endpoints(p,sites,0));print(' endpoints',len(cand),'Δθ',Counter(round(np.arccos(np.clip((t@r.T@p.r)[2,2],-1,1))/arm.DEG) for _,_,_,r,t,*rest in cand).most_common(6))
 b.planner.guard.close()
