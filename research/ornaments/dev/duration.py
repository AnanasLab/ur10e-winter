"""Nominal arm time of unique stopped targets. Numerical analysis of Isaac logs only."""
from pathlib import Path
import sys, json, numpy as np
from motion import blocked


def estimate(run):
    q=None; dt=0.;moves=0;star=None
    changes=0; arm_blocks=jaw_blocks=0; total=0;longest=0
    for line in (Path(run)/'0/decisions.jsonl').open():
        row=json.loads(line);c=row.get('command',{})
        if 'accepted' not in row or not c or 'q_target' not in c:continue
        if q is None:q=np.array(row['obs']['q']);home=q.copy()
        dest=np.array(c['q_target']); d=max(abs(dest-q))
        if d>.0005:
            # Hypothetical old opening on the arm leg, then full commanded
            # range at the new pose. Neither a servo model nor a safety test.
            prev=float(np.clip(row['obs']['gripper_width'],0,.14)); end=c['gripper_width']
            if end==0 and prev>.02: end=prev  # holding: encoder rather than requested 0
            changes+=int(abs(prev-end)>.0014)
            arm_blocks+=int(bool(blocked(q,prev,dest,prev)))
            if abs(prev-end)>.0001:jaw_blocks+=int(bool(blocked(dest,prev,dest,end)))
            t=max(.25,1.6*d/.18,(6.5*d/2)**.5); dt+=t; moves+=1;q=dest
            longest=max(longest,t); total+=int(t>6.)
            if star is None and max(abs(dest-home))<.002:star=dt
    return dict(moves=moves,star_s=None if star is None else round(star,1),arm_s=round(dt,1),
                combined=changes,geometry_arm=arm_blocks,geometry_jaw_at_arrival=jaw_blocks,
                longest_leg_s=round(longest,1),legs_over_6s=total)
if __name__=='__main__':
    for r in sys.argv[1:]:print(r,estimate(r))
