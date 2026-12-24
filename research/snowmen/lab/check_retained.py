"""Last-view diagnostic, with the old target taken from the first placement (not the label)."""
from vis import *
import csv, json, re, collections
from agent import seated
cv.setNumThreads(1)
S=Path(S)
rows=[]
placed=json.loads((S/'evidence/seats.json').read_text())
for tag in 'bcd':
    # In B, C, D no axial twist was applied at insertion. A new move has a
    # rounded expected coordinate and yaw in the log. Associate moves in order.
    starts=[]
    for line in (S/'runs'/(tag+'.log')).read_text().splitlines():
        if line.startswith('SCENE '): seed=line.split()[1]
        if line.startswith('move '):
            mat=re.search(r'move (\w+)\(\[([^]]+)\] θ(\d+) φ(-?\d+) .* -> \[([^]]+)\]',line)
            f,src,theta,yaw,goal=mat.groups(); record=(seed,f,theta,int(yaw),np.fromstring(goal,sep=' ')); new=True
        if line.startswith('seat ') and new:
            starts.append(record);new=False
    subset=[e for e in placed if e['last'].startswith(tag+'/')]
    assert len(starts)==len(subset)
    last=None
    for e,(seed,f,theta,yaw,goal) in zip(subset,starts):
        assert e['last'].split('/')[1]==seed and e['kind']==f and not float(theta)
        if not e['seen'] or not e['head']:continue
        root=S/'runs'/tag/seed
        if last!=root:
            t=max(int(a.name) for a in root.iterdir() if a.name.isnumeric()); last=root
            cams,_=load(f'{tag}/{seed}/{t}'); res=json.loads((root/'result.json').read_text())
        c=np.r_[goal[:2],HEIGHT[f]+86];d=check(cams,f,c,rz(yaw*DEG)); observed=bool(seated(d))
        end=res['stop_tick']/125; b=e['base']
        steps=[(k/500,code) for k,code,key in res['events_500hz'] if key==b and k/500<=end]
        active=bool(steps and steps[-1][1]=='joined');retained=b in res['counted']
        assert retained==e['final']; assert e['judge']
        gap=round(end-e['time'],3)
        rows.append(dict(start=e['last'],end=f'{tag}/{seed}/{t}',delay_s=gap,base=b,f=f,x=round(goal[0],2),y=round(goal[1],2),yaw=yaw,judge_at_stop=active,judge_after_hold=retained,observed=observed,error_mm=None if d is None else round(float(np.linalg.norm(d[0])),3),inliers=None if d is None else round(float(d[1]),3),last_event_s=steps[-1][0]))
        if not retained or not observed:print(rows[-1])
assert len(rows)==32
print('all',len(rows),'different exposure',sum(r['end']!=r['start'] for r in rows),'confusion',collections.Counter((r['judge_after_hold'],r['observed']) for r in rows))
print('vs stop',collections.Counter((r['judge_at_stop'],r['observed']) for r in rows),'delay',np.percentile([r['delay_s'] for r in rows],[0,50,100]))
with (S/'evidence/retained.csv').open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
