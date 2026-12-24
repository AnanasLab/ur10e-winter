"""Per-object clearance, reach and last pose in finished Isaac episodes."""
from pathlib import Path
import sys, json, numpy as np
from motion import INV
from collections import Counter

def describe(folder):
    p=Path(folder)/'0';m=json.loads((p/'manifest.json').read_bytes());r=json.loads((p/'result.json').read_bytes());
    toys={row['name']:row['size'][0] for row in m['objects'] if row['form']=='ornament'}
    rest={row['name']:(INV @ row['pose'])[:3,3] for row in m['objects'] if row['name'] in toys}
    missed={k for k in toys if k not in r['counted']}
    released={k:[] for k in missed};last={k:np.array(rest[k]) for k in toys};prev=Counter();seen=Counter();bmax=Counter();recent=[]
    for row in map(json.loads,(p/'steps.jsonl').open()):
        if row['tick']>r['stop_tick']:break
        T={k for t in row['contacts'] if any('finger_pad' in a for a in t) for k in t if k in missed}
        for k in missed:
            if k in T:seen[k]+=1
            if k in T or prev[k] or row['tick']==r['stop_tick']:
                x=(INV @ row['objects'][k]['pose'])[:3,3];last[k]=x;bmax[k]=max(bmax[k],x[2])
                if prev[k] and k not in T:
                    released[k].append((round(row['tick']/125,3),[round(v*1000) for v in x]))
            prev[k]=k in T
    fmt=lambda x:[int(u) for u in (1000*x).round()]
    print(m['seed'],r['score'],r['maximum'],r['completed_s'])
    for k in sorted(missed):
        print(k,round(1000*toys[k]),'start',fmt(rest[k]),'end',fmt(last[k]),'ticks',seen[k],'max height',round(bmax[k]*1000),'release',released[k][:8])
    print('events',[(t/500,e,k) for t,e,k in r['events_500hz']][:18])
if __name__=='__main__':
 for x in sys.argv[2:]: describe(f'runs/{sys.argv[1]}-{x}')
