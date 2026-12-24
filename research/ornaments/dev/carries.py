"""Post-mortem on saved Isaac logs. Never imported by the participant."""
from pathlib import Path
import sys, json
import numpy as np
from audit import load, write
from motion import fk, INV
from hang import INSPECT

PADS={'left_inner_finger_pad','right_inner_finger_pad'}


def measure(seed,prefix='final'):
    p=Path(f'runs/{prefix}-{seed}/0')
    meta=load(p/'manifest.json'); r=load(p/'result.json')
    widths={x['name']:x['size'][0] for x in meta['objects'] if x['form']=='ornament'}
    # Active target determines the instant of release, not detection of a
    # cup. The runner applies the command *after* tick accepted.
    opened=[]; prev=None
    for s in map(json.loads,(p/'decisions.jsonl').open()):
        c=s.get('command',{})
        if 'accepted' not in s or 'gripper_width' not in c:continue
        w=c['gripper_width']
        if prev==0 and w>0.02: opened.append(s['accepted'])
        prev=w
    snap=None; rows=[]; lamps=[]; touched={k:[] for k in widths}
    for step in map(json.loads,(p/'steps.jsonl').open()):
        t=step['tick']; q=step['q']; hits={k:set() for k in widths}
        for a,b in step['contacts']:
            if a in PADS and b in hits:hits[b].add(a)
            if b in PADS and a in hits:hits[a].add(b)
        pinched=[k for k,v in hits.items() if v==PADS]
        if not pinched and not snap:continue
        for k in pinched:
            z=(INV@np.asarray(step['objects'][k]['pose']))[2,3]
            if z-widths[k]/2>.05:touched[k].append(t)
        if np.max(abs(q-INSPECT))<.0009 and max(map(abs,step['dq']))<.002 and len(pinched)==1:
            snap=(step,pinched[0])
        if t not in opened or not snap:continue
        inspect,k=snap; snap=None
        # Convert the ball's pole and its axis to the same moving tool frame.
        A,B=fk([inspect['q'],step['q']])[0]
        def at(row,arm):
            mat=INV@np.asarray(row['objects'][k]['pose'])
            pole=mat[:3,3]+mat[:3,2]*(widths[k]/2+.00788)
            return arm[:,:3].T@(pole-arm[:,3]),arm[:,:3].T@mat[:3,2],pole,mat[:3,3]
        x,n,_,_=at(inspect,A); y,m,pole,body=at(step,B)
        cups={name:(INV@np.asarray(v['pose']))[:3,3] for name,v in step['objects'].items() if name.startswith('noel')}
        near=min(cups,key=lambda name:np.linalg.norm(cups[name]-pole)); gap=np.linalg.norm(cups[near]-pole)
        close=any((a==k and b.startswith('noel')) or (b==k and a.startswith('noel')) for a,b in step['contacts'])
        released=k in pinched
        rows.append(dict(seed=seed,ball=k,diameter_mm=round(1000*widths[k]),
                    inspected_s=inspect['tick']/125,opening_s=t/125,still_pinched=int(released),
                    place='tree' if gap<.06 else 'table' if body[2]<widths[k]/2+.02 else 'other',
                    axis_delta_deg=round(float(np.degrees(np.arccos(np.clip(n@m,-1,1)))),2),
                    pole_delta_mm=round(float(1000*np.linalg.norm(x-y)),2),
                    width_delta_mm=round(1000*(step['width_m']-inspect['width_m']),3),
                    closest_hanger=near,pole_to_hanger_mm=round(float(1000*gap),2),
                    touching_cup=int(close),counted_at_finish=int(k in r['counted'])))
    # Lift intervals, only for the report. A dot at least 0.008 s long.
    for k,times in touched.items():
        if not times:continue
        group=times[0];prev=group
        for t in times[1:]:
            if t>prev+1:
                lamps.append([seed,k,group/125,(prev+1)/125]);group=t
            prev=t
        lamps.append([seed,k,group/125,(prev+1)/125])
    return rows,lamps


def collect(seeds,save=False,prefix='final',dst='report'):
    carries=[]; spans=[]
    for seed in seeds:
        rows,lamps=measure(seed,prefix);carries.extend(rows);spans.extend(lamps)
        for row in rows: print(' '.join(map(str,row.values())))
    if save:
        if carries:write(Path(dst)/'carries.csv',carries)
        Path('dev/lifts-'+prefix+'.json').write_text(json.dumps(spans))
    return carries,spans

if __name__=='__main__':
    if sys.argv[1:]:collect(map(int,sys.argv[1:]))
    else:collect(range(760,765),False,'proof')
