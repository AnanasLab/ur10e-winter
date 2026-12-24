"""Detect damaging touches of empty cups on completed logs, including ones allowed as gameplay."""
from pathlib import Path
import sys, json, numpy as np
from collections import Counter
from motion import INV
from magnets import sites

def trace(prefix,n):
 p=Path(f'runs/{prefix}-{n}/0');m=json.loads((p/'manifest.json').read_text());o=json.loads((p/'result.json').read_text());s=o['stop_tick'];assert (p.parent/'summary.json').exists()
 a={r['name']:INV@r['pose'] for r in m['objects']};ref=np.array(list(sites(a['fir'][:3,3])));
 cups={k:np.argmin(np.linalg.norm(ref-T[:3,3],axis=1)) for k,T in a.items() if k.startswith('noel')}
 hits=Counter();first={};angles=Counter();drop={};print(n,'slots',list(map(int,cups.values())))
 for row in map(json.loads,(p/'steps.jsonl').open()):
  t=row['tick']/125
  for pair in row['contacts']:
   for k in pair:
    if k not in cups:continue
    other=pair[1] if pair[0]==k else pair[0]
    if other=='fir':continue
    if other.startswith('lead_'):other='cable'
    hit=(k,other);hits[hit]+=1;first.setdefault(hit,round(t,3))
  for k,j in cups.items():
   z=row['objects'][k]['pose'][2][2]
   if z<.5:
    drop.setdefault(k,t);angles[k]=max(angles[k],np.rad2deg(np.arccos(np.clip(z,-1,1))))
 for k,j in cups.items():
  print('slot',j, k, '>60° at',drop.get(k,'-'),'max if >60°',round(angles[k]), 'first contacts @ sec x ticks',sorted([(first[pair],pair[1],v) for pair,v in hits.items() if pair[0]==k])[:9])
if __name__=='__main__':
 for n in sys.argv[2:]:trace(sys.argv[1],int(n))
