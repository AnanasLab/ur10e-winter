from vis import *
from collections import Counter
from scipy.spatial import cKDTree
stats=[];counts=Counter();tt=0
for i in range(*map(int,sys.argv[1:])):
 cams,lab=load(i);t=time.monotonic();parts=[p for p in detect(cams) if p is not None];tt+=time.monotonic()-t
 print('scene',i,'time',round(time.monotonic()-t,3))
 for f,c,r in lab:
    p=min(parts,key=lambda p:np.linalg.norm(p.xy-c[:2]));d=np.linalg.norm(p.xy-c[:2]);dt=p.c-c
    e=np.arccos(np.clip(p.r[:,2]@r[:,2],-1,1))/DEG;theta=np.arccos(np.clip(r[2,2],-1,1))/DEG
    phi=np.arctan2(r[1,2],r[0,2])/DEG if theta>1 else np.arctan2(r[1,0],r[0,0])/DEG
    u=np.arccos(np.clip(abs(p.r[:,0]@r[:,0]),-1,1))/DEG
    err='miss' if d>35 else 'form' if f!=p.f else 'tilt' if e>20 else 'xy' if d>4 else 'yaw' if u>15 and f in ('earmuffs','scarf') else 'ok'
    counts[err]+=1
    if i<2 or err!='ok' or theta<1: print(f'{f:8s} {theta:3.0f} {phi:4.0f} | {d:4.1f} {e:3.0f} {u:3.0f} {err:5s} {p}')
    if d<30 and f==p.f:stats.append((f,np.r_[theta,dt,d,e,u,p.err,p.margin,p.n]))
print('counts',counts,'time',round(tt,1))
a=np.array([v for _,v in stats]);
for m in [a,a[(a[:,0]<1)&(a[:,5]<1)],a[(a[:,0]>5)&(a[:,5]<20)]]:
 if len(m):print(len(m),np.percentile(m,[10,50,90],axis=0).round(2))
