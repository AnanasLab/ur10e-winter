"""Post-mortem on the last unsuccessful regrasp. No state passed to a live agent."""
from pathlib import Path
import json, numpy as np
from motion import INV, rest
from hang import AZ,grab,stations,drop
from spheres import tracks
from audit import write, load
from assemble import rows

def run(gen):
    while True:
        try:next(gen)
        except StopIteration as e:return e.value

p=Path('runs/proof-764/0')
r=load(p/'result.json'); stop=r['stop_tick']
last=[row for row in rows('subcycles') if row['seed']=='764'][-1]
assert last['operation']=='relocate' and last['release_grip']=='ball6'
first=round(125*float(last['release_s']))
diam={o['name']:o['size'][0] for o in load(p/'manifest.json')['objects'] if o['form']=='ornament' and o['name'] not in r['counted']}
T={}
for s in map(json.loads,(p/'steps.jsonl').open()):
    if first<=s['tick']<=stop:T[s['tick']]={k:(INV@s['objects'][k]['pose'])[:3,3] for k in diam}
assert len(T)==stop-first+1
p0=T[first]['ball6']; sample=[]
for t in range(first,stop+1):
    x=T[t]['ball6'];d=np.linalg.norm(x[:2]-p0[:2]);sample.append(dict(t_s=t/125,x_mm=round(x[0]*1000,3),y_mm=round(x[1]*1000,3),distance_xy_mm=round(d*1000,3)))
print('Peak horizontal displacement:',max(sample,key=lambda x:x['distance_xy_mm']))
write(Path('report/last-roll.csv'),sample)
assert run(grab(rest,np.array([.54,.205,.035]),AZ,.013)) is not None
out=[]
for start in (67.60,71.40):
    snaps=[[np.array([*T[t][k][:2],diam[k]/2]) for k in diam] for t in range(round(125*start),round(125*start)+400,40)]
    items=list(tracks(snaps))
    for pt,span,_ in items:
        name=min(diam,key=lambda k:np.linalg.norm(T[round(125*start)][k]-pt));others=[q for q,_,_ in items if q is not pt]
        direct=run(grab(rest,pt,AZ,span,False,others));tf=run(grab(rest,pt,AZ,span,True,others));puts=list(stations(pt,others,tf))[:3] if tf else []
        n=sum(drop(put,2*pt[2],tf) is not None and run(grab(rest,put,AZ,.013,False,others)) is not None for put in puts)
        out.append(dict(start_s=start,object=name,x_mm=round(1000*pt[0],2),y_mm=round(1000*pt[1],2),radius_mm=round(1000*pt[2],2),span_mm=round(span*1000,2),direct=int(direct is not None),first_pick=int(tf is not None),open_sites=len(puts),candidate_pairs=n))
write(Path('report/last-grasps.csv'),out)
print([r for r in out if r['object']=='ball6' or r['candidate_pairs']])
