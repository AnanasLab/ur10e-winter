"""Score the frozen detector by form, tilt and neighbour distance on Isaac dev RGB only."""
from vis import *
from agent import Builder
from scipy.optimize import linear_sum_assignment
from collections import Counter
from pathlib import Path
import csv

def cases():
    for i in range(16):
        cams,labels=load(i); ps=Builder(None).scan(cams)
        ds=np.array([[np.linalg.norm(p.xy-c[:2]) for p in ps] for f,c,r in labels]); match=dict(zip(*linear_sum_assignment(ds.clip(max=30))))
        for j,(f,c,r) in enumerate(labels):
            tilt=np.degrees(np.arccos(r[2,2].clip(-1,1)))
            near=min(np.linalg.norm(c[:2]-v[:2]) for k,(g,v,z) in enumerate(labels) if k!=j)
            row=dict(scene=i,idx=j,form=f,tilt_deg=round(tilt,2),posture='up' if r[2,2]>.999 else 'inverted' if tilt>155 else 'rest',nearest_mm=round(near,2),dist_group='near' if near<100 else 'far',est='',views='',xy_mm='',axis_deg='',yaw_deg='',right=0,pose=0,reverse=0)
            col=match.get(j)
            if col is not None and ds[j,col]<30:
                p=ps[col]; angle=np.degrees(np.arccos((p.r[:,2]@r[:,2]).clip(-1,1)))
                delta=ds[j,col]; correct=f==p.f
                yaw=float(np.degrees(np.arccos((p.r[:,0]@r[:,0]).clip(-1,1))))
                row.update(est=p.f,views=p.n,xy_mm=round(delta,4),axis_deg=round(angle,3),yaw_deg=round(yaw,3) if r[2,2]>.999 and p.up else '',right=int(correct),pose=int(correct and delta<4 and angle<20),reverse=int(correct and angle>90))
            yield row

rows=list(cases());out=Path(S,'evidence','scan.csv')
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for attr in ['form','posture','dist_group']:
    for key in sorted({x[attr] for x in rows}):
        sel=[x for x in rows if x[attr]==key];yaw=[x['yaw_deg'] for x in sel if x['yaw_deg']!='' and x['right']]
        print(attr,key,'N',len(sel),'form/pose/rev',*[sum(x[k] for x in sel) for k in ('right','pose','reverse')], 'yaw',len(yaw),np.round(np.percentile(yaw,[50,90,100]),1) if yaw else '-')
assert len(rows)==183
print("total",[sum(x[k] for x in rows) for k in ("right","pose","reverse")])
