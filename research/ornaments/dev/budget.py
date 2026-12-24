"""Break down actual elapsed time for long runs, based on the Isaac command log."""
from pathlib import Path
import sys,json,numpy as np
import collections
from hang import INSPECT,rest,EAST,NORTH,offset,Z,fk

def describe(n,prefix='final'):
    data=Path(f'runs/{prefix}-{n}/0');r=json.loads((data/'result.json').read_bytes());
    p=rest;w=0.0;last=0;arm=0;logs=[]
    for row in map(json.loads,(data/'decisions.jsonl').open()):
        c=row.get('command',{})
        if 'accepted' not in row or not c or 'q_target' not in c:continue
        t=row['accepted']/125; q=np.array(c['q_target']); d=max(abs(p-q)); b=c['gripper_width']
        if abs(b-w)<.001 and d<.0005:continue
        if d>.0005:arm+=max(.25,1.6*d/.18,(6.5*d/2)**.5)
        pose=next((k for k,v in [('home',rest),('inspect',INSPECT),('east',EAST),('north',NORTH)] if max(abs(q-v))<.001),'')
        obj=fk(q)[0][0];pos=obj[:,3]+obj[:,:3]@(offset(row['obs']['gripper_width'])+Z*.017)
        logs.append([t,b,w,row['obs']['gripper_width'],np.rint(pos*1000).astype(int).tolist(),pose,arm,d]);p=q;w=b;last=t
    print(n, 'num targets',len(logs),r['stop_tick']/125)
    prev=0.
    for i,(t,b,w,z,pt,pose,arm,d) in enumerate(logs):
        if not (pose in ['home','inspect'] or (w==0 and b>0) or (w>0 and b==0)):continue
        print(f'{t:6.1f} {arm:4.0f}',str(i),pose or ('close' if b==0 else 'release'),pt if not pose else '',round(1000*z),f'Δt {t-prev:.1f}');prev=t
    print('stopped',r['stop_tick']/125)

if __name__=='__main__':
 for n in sys.argv[1:]:describe(n)
