from vis import *
from collections import defaultdict, Counter
from scipy.spatial import cKDTree
stats=defaultdict(list);counts=Counter();tmp=[]
for i in range(int(sys.argv[1])):
 cams,lab=load(i);cs=find(cams);tt=time.monotonic()
 for f,c,r in lab:
    h=min(cs,key=lambda p:np.linalg.norm(p[:2]-c[:2])); ctr=np.r_[h[:2],26.]
    if np.linalg.norm(h[:2]-c[:2])>40:continue
    ps=patches(cams,ctr)
    if i==-1:print(f,c.round(0))
    good=0
    for p in ps:
        pred=(p.n@CAD['v_'+f].T if False else ((p.n@r)@CAD['v_'+f].T)).max(axis=1)
        approx=support(f,p.n@r)
        delta=(p.b-p.n@(c-p.o))-pred
        shift=delta@DIR/len(DIR)*2*p.scale
        e=np.mean(abs(delta));sig=delta.std();d=np.median(delta)
        if i==-1:print(f' {p.key:13s} {p.scale:.2f} {p.area:4.0f} {e:.2f} {d:.2f} {sig:.2f}',shift.round(2),np.mean(abs(pred-approx)).round(2))
        if e<3:good+=1
        stats[p.key].append([e,d,sig,*shift,np.mean(abs(pred-approx))])
    counts[good]+=1
    if good<2:tmp.append((i,f,c.round().astype(int).tolist(),len(ps)))
 print('time',i,round(time.monotonic()-tt,3))
print(counts,len(tmp),tmp[:4])
for k,a in stats.items():
 q=np.array(a);print(k,len(a),np.percentile(q,[10,50,90],axis=0).round(2),np.mean(q[q[:,0]<3],axis=0).round(2))
