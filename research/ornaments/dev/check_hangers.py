"""Finished cases only. Compare fixings with the sectors swept by the real policy."""
from pathlib import Path
import sys, json, numpy as np
from motion import INV, fk, rest
from magnets import sites
from hang import EAST, NORTH
from carries import measure

def trace(prefix,n):
 p=Path(f'runs/{prefix}-{n}/0');m=json.loads((p/'manifest.json').read_text());o=json.loads((p/'result.json').read_text());s=o['stop_tick'];assert (p.parent/'summary.json').exists()
 a={r['name']:INV@r['pose'] for r in m['objects']};ref=np.array(list(sites(a['fir'][:3,3])));
 cups={k:np.argmin(np.linalg.norm(ref-T[:3,3],axis=1)) for k,T in a.items() if k.startswith('noel')}
 moves,_=measure(n,prefix);taken=[r['closest_hanger'] for r in moves if r['counted_at_finish']]
 print(n,'counted',taken,'stop',round(s/125,2))
 with (p/'steps.jsonl').open('rb') as f:
  f.seek(max(f.seek(0,2)-6500000,0));f.readline();tt=[]
  for row in map(json.loads,f):
   t=row['tick'];
   if t==s:last=row
   if t%32==0 and s-11*125<t<s:
    q=np.array(row['q']);v=np.array([max(abs(q-u)) for u in (rest,EAST,NORTH)]);tt.append((round(t/125,2),['H','E','N'][v.argmin()] if v.min()<.002 else '-'))
 print(' '.join(str(t)+u for t,u in tt if u!='-'))
 for k,j in cups.items():
  b=INV@last['objects'][k]['pose'];ang=np.degrees(np.arccos(np.clip(b[2,2],-1,1)))
  print('filled' if k in taken else 'free',k,int(j),'now',(1000*b[:3,3]).round(1),'deg',round(ang,1),'shift_mm',round(np.linalg.norm(b[:3,3]-a[k][:3,3])*1000,1))

if __name__=='__main__':
 for n in sys.argv[2:]:trace(sys.argv[1],int(n))
