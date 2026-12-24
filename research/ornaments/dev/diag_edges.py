"""Check first and final holder positions. Verify offline only on completed series."""
from pathlib import Path
from collections import Counter
from motion import INV
from magnets import sites
import sys, json, numpy as np
from audit import write

def first_last(prefix,n):
 p=Path(f'runs/{prefix}-{n}/0');m=json.loads((p/'manifest.json').read_text());o=json.loads((p/'result.json').read_text());s=o['stop_tick'];assert (p.parent/'summary.json').exists()
 a={r['name']:INV@r['pose'] for r in m['objects']};ref=np.array(list(sites(a['fir'][:3,3])));
 cups={k:np.argmin(np.linalg.norm(ref-T[:3,3],axis=1)) for k,T in a.items() if k.startswith('noel')}
 with (p/'steps.jsonl').open('rb') as f:
  first=json.loads(next(f));f.seek(max(f.seek(0,2)-6500000,0));f.readline()
  for row in map(json.loads,f):
   t=row['tick'];
   if t==s:last=row;break
 for k,j in cups.items():
  A=INV@first['objects'][k]['pose'];B=INV@last['objects'][k]['pose'];
  change=lambda u:round(1000*np.linalg.norm(u[:3,3]-a[k][:3,3]),2)
  angle=lambda u:round(float(np.degrees(np.arccos(np.clip(u[2,2],-1,1)))),1)
  yield dict(seed=n,cup=k,site=j,in_search=int(j not in [3,4,5,6]),first_ms=first['tick']*8,start_tilt_deg=angle(A),start_delta_mm=change(A),stop_tilt_deg=angle(B),stop_delta_mm=change(B))

if __name__=='__main__':
 from series_ids import by_prefix
 prefix=sys.argv[1];series=by_prefix[prefix];ids=[int(i) for i in sys.argv[2:]]
 rows=[r for i in ids or series.seeds for r in first_last(prefix,i)]
 print('total',len(rows),'in search',sum(r['in_search'] for r in rows))
 for r in rows:
  if max(r['start_tilt_deg'],r['stop_tilt_deg'])>65:print(*r.values())
 if not ids:write(series.path/'holders.csv',rows)
