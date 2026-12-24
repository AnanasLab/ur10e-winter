from check_last import S, load, np, vision, agent, sys
for key in sys.argv[1:]:
 cams,lab=load(key if '/' in key else int(key))
 b=agent.Builder(None);b.towers=[c[:2] for f,c,r in lab if f=='base' and r[2,2]>.99 and any(ff=='scarf' and cc[2]>57 and np.linalg.norm(cc[:2]-c[:2])<5 and rr[2,2]>.99 for ff,cc,rr in lab)]
 ps=b.scan(cams);print(key,'extra',vision.find(cams)[1]);
 for x in ps:
    q=[(a.f,int(np.linalg.norm(a.xy-x.xy))) for a in ps if a is not x and np.linalg.norm(a.xy-x.xy)<100]
    if q:print(x,q)
 print('choice',b.choose(ps));b.planner.guard.close()
