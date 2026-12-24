from staged import *
counts=Counter();L=[]
for x,cams,f,c,r,goal,center in data(sys.argv[1:]):
    p=fit(cams,goal,[f]);up=r[2,2]>.9999; h=fit(cams,goal,[f],upright=True)
    if not p or not h:continue
    d=check(cams,f,h.c,h.r)
    err=99 if not d else np.linalg.norm(d[0]);score=d[1] if d else 0
    accept=p.up or (h.n>=2 and h.err<p.err+.4 and h.err<2.6 and err<2.8 and score>.74 and np.linalg.norm(h.c-goal)<16)
    if p.up!=up or accept!=up or (not p.up and err<3):print(x,f,int(up),int(p.up),int(accept),round(float(h.err-p.err),2),round(float(h.err),2),round(float(err),1),round(float(score),2),round(float(np.linalg.norm(h.c-goal)),1),round(float(np.linalg.norm(h.xy-c[:2])),1))
    counts[up,accept]+=1;L.append((x,up,accept))
print(counts)
