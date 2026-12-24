"""Compare turnover plans (not simulated results) on stored views with the same obstacles."""
from check_last import S, load, np, vision, agent,plan,arm,sys
from time import monotonic
print('source', plan.__file__)
for i in [*range(16),'d/25/18','d/25/19','d/25/20','repeat/122/32','repeat/122/33']:
    cams,lab=load(i);b=agent.Builder(None);b.towers=[np.array(a) for a in [[144.3,179.1],[-144.1,-11.2]]] if str(i).startswith('d/') else [c[:2] for f,c,r in lab if f=='base' and r[2,2]>.99 and any(ff=='scarf' and cc[2]>57 and np.linalg.norm(cc[:2]-c[:2])<5 and rr[2,2]>.99 for ff,cc,rr in lab)]
    ps=b.scan(cams)
    for j,p in enumerate(ps):
        if p.theta<100:continue
        now=monotonic();m=b.plan(p,ps,b.towers)
        print(i,j,p.f,round(p.theta),round(np.arccos(m.r[2,2].clip(-1,1))/arm.DEG) if m else -1,round(monotonic()-now,3),m)
    b.planner.guard.close()
