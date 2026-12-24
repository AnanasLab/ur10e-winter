"""Angular drift of the pole axis in the gripper from saved Isaac transforms."""
import json,sys
from pathlib import Path
import numpy as np
from motion import fk,INV

def trace(seed,key,enter,leave):
    p=Path(f'runs/final-{seed}/0')
    radius=next(k['size'][0] for k in json.loads((p/'manifest.json').read_bytes())['objects'] if k['name']==key)/2
    rows=[]
    for i,line in enumerate((p/'steps.jsonl').open(),1):
        if i<round(125*enter):continue
        if i>round(125*leave):break
        a=json.loads(line);assert a['tick']==i;rows.append(a)
    t=np.array([i['tick']/125 for i in rows]);q=np.array([i['q'] for i in rows]);tcp=fk(q)[0]; mat=INV@np.stack([i['objects'][key]['pose'] for i in rows]); R=tcp[:,:,:3].transpose(0,2,1)
    axis=np.einsum('tij,tj->ti',R,mat[:,:3,2]); angle=np.degrees(np.arccos(np.clip(axis@axis[0],-1,1)))
    pole=mat[:,:3,3]+mat[:,:3,2]*(radius+.00788); rel=np.einsum('tij,tj->ti',R,pole-tcp[:,:,3]); drift=np.linalg.norm(rel-rel[0],axis=1)*1e3
    contact=[', '.join(b if a==key else a for a,b in step['contacts'] if key in (a,b) and 'pad' not in a+b) for step in rows]
    return t, angle, drift, contact, rows

if __name__=='__main__':
    t,a,d,c,rows=trace(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:5]));last=-1
    for i,r in enumerate(rows):
        if i==len(rows)-1 or t[i]-last>=.25 or (c[i]!=c[i-1] and i>0) or (abs(a[i]-a[i-1])>.9 and i>0):
            last=t[i]; print(round(last,3), round(float(a[i]),2),round(float(d[i]),2),round(1000*r['width_m'],3),c[i]);
