"""Released ornaments: measured relative pose and motion, completed episodes only."""
from pathlib import Path
import sys,json, numpy as np
from collections import Counter
from motion import INV
from audit import write
from carries import PADS


def calc(prefix,i):
    p=Path(f'runs/{prefix}-{i}/0')
    m=json.loads((p/'manifest.json').read_text());o=json.loads((p/'result.json').read_text());s=o['stop_tick']
    w={x['name']:x['size'][0] for x in m['objects'] if x['form']=='ornament'}
    joined={}
    for t,tag,k in o['events_500hz']:
        if tag=='joined' and k in w:joined.setdefault(k,t/500)
    if not joined:return []
    data={k:[] for k in joined}
    start=int(min(joined.values())*125)-125
    for step in map(json.loads,(p/'steps.jsonl').open()):
        tick=step['tick']; t=tick/125
        if tick<start:continue
        cups=None
        for k,t0 in joined.items():
            if t<t0-.35:continue
            pads={a if a in PADS else b for a,b in step['contacts'] if k in (a,b) and (a in PADS or b in PADS)}
            b=step['objects'][k]; A=INV@b['pose']; center=A[:3,3];ax=A[:3,2];pole=center+(w[k]/2+.00788)*ax
            if cups is None:cups=np.array([(INV@q['pose'])[:3,3] for name,q in step['objects'].items() if name.startswith('noel')])
            dd=np.linalg.norm(cups-pole,axis=1);j=dd.argmin();near=cups[j];tilt=np.rad2deg(np.arccos(np.clip(ax[-1],-1,1)))
            data[k].append([tick,t,len(pads),dd[j]*1000,tilt,np.linalg.norm(b['velocity'][:3])*1000,np.linalg.norm(b['velocity'][3:]),*center*1e3,*near*1e3])
    output=[]
    for k,t0 in joined.items():
        a=np.array(data[k]);t=a[:,1]; pads=a[:,2];
        u=a[(pads>0)&(t<t0+1.5)&(a[:,3]<20)]; release=u[-1,1] if len(u) else t0
        tail=a[a[:,0]>=s-125]; late=a[t>=release+.2]; early=late[late[:,1]<release+1.7]
        if not len(early):continue
        bang=np.array([v[0]/500 for v in o['events_500hz'] if v[1]=='lost' and v[2]==k]);l=bang[bang>release+1]
        row=dict(seed=i,ball=k,d_mm=round(w[k]*1000),scored=int(k in o['counted']),join_s=t0,open_pad_s=release,
            breaks_1s=len(l),first_break_after_s=round(l[0]-release,3) if len(l) else None,
            max_tilt_deg=round(max(early[:,4]),1),peak_v_mm_s=round(max(early[:,5]),1),
            end_tilt_deg=round(max(tail[:,4]),1),end_gap_mm=round(max(tail[:,3]),2),
            end_swing_mm=round(np.linalg.norm(np.ptp(tail[:,7:10],axis=0)),1),end_cup_mm=round(np.linalg.norm(np.ptp(tail[:,10:13],axis=0)),1))
        output.append(row)
    return output
if __name__=='__main__':
    prefix=sys.argv[1];lo={'trial':630,'proof':760,'final':511}[prefix];ids=[int(i) for i in sys.argv[2:]]
    rows=[r for i in ids or range(lo,lo+5) for r in calc(prefix,i)]
    if rows:print(*rows[0].keys());
    for r in rows:print(*r.values())
    if not ids and rows:
        p=Path('report')/{'trial':'second','proof':'.','final':'base'}[prefix];p.mkdir(exist_ok=True)
        write(p/'motion.csv',rows)
