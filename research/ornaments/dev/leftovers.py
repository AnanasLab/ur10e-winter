"""Post-mortem reach diagnostics. Coordinates from finished episodes used for geometry only."""
import sys,json, numpy as np
from pathlib import Path
sys.path.insert(0,'dev/clearance')
import hang,motion
from motion import rest,INV,fk,blocked,safe,valid,ik,Z,grasp
from hang import direction, centre_offset,slant,AZ
from standstudy import evaluate


def leftover(i):
    p=Path(f'runs/trial-{i}/0')
    m=json.loads((p/'manifest.json').read_text());o=json.loads((p/'result.json').read_text());s=o['stop_tick'];assert (p.parent/'summary.json').exists()
    w={x['name']:x['size'][0] for x in m['objects'] if x['form']=='ornament' and x['name'] not in o['counted']}
    track={k:[] for k in w};angles=[]
    with (p/'steps.jsonl').open('rb') as f:
        f.seek(max(f.seek(0,2)-7000000,0));f.readline()
        for row in map(json.loads,f):
            if row['tick']>s:break
            if row['tick']<s-470:continue
            if row['tick']%50==0:angles.append([row['tick']/125,round(max(abs(row['q']-rest)),1)])
            for k in w:track[k].append((INV@row['objects'][k]['pose'])[:3,3])
    print('recent q',angles,'az',np.degrees(AZ))
    pts=[]
    for k,arr in track.items():
        x,y,z=np.median(arr,axis=0);amp=np.ptp(arr,axis=0)/2
        if z>w[k]/2+.004:continue
        pts.append([k,np.array([x,y,w[k]/2]),amp[0]])
    return pts


def spots(p,span,others):
    plan,ts=evaluate(hang.grab(rest,p,AZ,span,True,others));rad=p[2];w=2*rad;d=direction(AZ);o=hang.clearance(p,others)
    solo=evaluate(hang.grab(rest,p,AZ,span,True,()))[0];print(' clearance',round(1000*o),'grasp',bool(plan),'solo',bool(solo),'ms',round(sum(ts)))
    if plan:
        sites=list(hang.stations(p,others,plan))
        for put in sites[:4]:
            land=hang.drop(put,w,plan);take,_=evaluate(hang.grab(rest,put,AZ,.013,False,others));
            print('  put',np.round(put*1000),'ok',land is not None,bool(take))
    return bool(plan)

if __name__=='__main__':
 for i in sys.argv[1:]:
    pts=leftover(i);print(i)
    for k,p,s in pts:
        others=[q for _,q,_ in pts if q is not p];print(' ',k,'p',np.round(p*1e3),'amp',round(s*1e3))
        spots(p,s,others)
