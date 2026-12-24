"""How do subsequent pushes affect the radius of previously tracked gifts?
Post hoc only: two reference poses in the instantaneous trunk frame.
This does not score a trial (no height, velocity or support checks).
"""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv,json,pickle
import numpy as np

root=Path(__file__).resolve().parents[1]
E=root/'evidence'

@lru_cache(maxsize=3)
def transforms(batch,seed,snapshot):
    with (root/f'tests/{batch}/{seed}/{snapshot}.pkl').open('rb') as f:
        return np.array([mat for _,_,mat in pickle.load(f)['eval']])


def measure(x,j):
    pos=transforms(x['batch'],x['seed'],j)
    center=pos[int(x['gift'])-1,:3,3]
    origin=pos[-1,:3,3]
    local=pos[-1,:3,:3].T@(center-origin)
    return center,origin,1000*np.linalg.norm(local[:2])


def main():
    with (E/'measurement.csv').open() as f:
        prior=[x for x in csv.DictReader(f) if x['role']=='prior']
    rows=[]
    for r in prior:
        i=int(r['snapshot']);a,u,d0=measure(r,i-1);b,v,d1=measure(r,i)
        gift_mm=1000*np.linalg.norm((a-b)[:2]);origin_mm=1000*np.linalg.norm((u-v)[:2])
        assert abs(float(r['distance_mm'])-d1)<.0051
        assert abs(float(r['actual_move_mm'])-gift_mm)<.0051
        kind={ (True,True):'in_in',(True,False):'in_out',(False,True):'out_in',(False,False):'out_out'}[d0<=150,d1<=150]
        rows.append(dict(batch=r['batch'],seed=r['seed'],snapshot=i,gift=r['gift'],before_radius_mm=round(d0,3),after_radius_mm=round(d1,3),
                         gift_shift_xy_mm=round(gift_mm,3),tree_shift_xy_mm=round(origin_mm,3),radius_change=kind))
    assert len(rows)==len(set((r['batch'],r['seed'],r['snapshot'],r['gift'])for r in rows))==272
    with (E/'retention.csv').open('w',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print(dict(Counter(x['radius_change'] for x in rows)))
    for row in rows:
        if row['radius_change']=='in_out':print(*row.values())
    print('in_out, gift movement <1 mm:',sum(r['radius_change']=='in_out' and r['gift_shift_xy_mm']<1 for r in rows))

if __name__=='__main__':main()
