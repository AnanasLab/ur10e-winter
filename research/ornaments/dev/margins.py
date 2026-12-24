"""Offline geometry of logged Isaac commands. No stand drivers or hardware calls."""
from pathlib import Path
from collections import Counter
import sys, json, numpy as np
from sorbonne_control.control import Guard, HOME, vector, ARM
from sorbonne.model import fk
from audit import write

# POS+feedback: measured pad widths in the 256 positions of the public model.
angles=np.asarray(ARM['pre_angles'])
poses=fk(np.tile(HOME[:6],(len(angles),1)),np.arange(256))
gaps=np.maximum(0,np.linalg.norm(poses['left_inner_finger_pad'][:,:3,3]-poses['right_inner_finger_pad'][:,:3,3],axis=1)-.0075)
def pos(w):return int(np.argmin(abs(gaps-w)))
def feedback(q,j):return vector(np.r_[q,angles[j]])

def paths(seed,folder,g):
    q=None; J=None; records=[]; prev=None
    for row in map(json.loads,(folder/'0/decisions.jsonl').open()):
        c=row.get('command',{})
        if 'accepted' not in row or not c or 'q_target' not in c:continue
        cur=np.array(c['q_target']); goal=c['gripper_width']; gap=row['obs']['gripper_width'];now=pos(gap)
        if q is None:q=np.array(row['obs']['q']); J=now
        diff=max(abs(cur-q)); moving=diff>.0005
        new=pos(goal)
        # For a close starting from rest use observed compression *at the end*
        # of that close below, not a fictional width zero through the payload.
        if prev is None or moving or abs(prev['goal']-goal)>.0001:
            if prev is not None:prev['after']=now
            prev=dict(seed=seed,t=row['tick']/125,q=q,cur=cur,diff=diff,moving=moving,start=now,cmd=new,goal=goal,after=now)
            records.append(prev)
            if moving:q=cur
        else:prev['after']=now
    for i,leg in enumerate(records):
        a,b=leg['start'],leg['after'];x=leg['q'];y=leg['cur'] if leg['moving'] else x
        main=g.path(feedback(x,a),feedback(y,a)) if leg['moving'] else ''
        jaw=g.path(feedback(y,a),feedback(y,b)) if abs(a-b)>1 else ''
        full=g.path(feedback(y,a),feedback(y,leg['cmd'])) if abs(a-leg['cmd'])>1 and not (leg['cmd']>a and abs(a-b)<2) else ''
        yield dict(seed=seed,leg=i,at_s=leg['t'],moving=int(leg['moving']),delta_rad=round(float(leg['diff']),4),pos_before=a,pos_target=leg['cmd'],pos_after=b,arm_issue=main,jaw_issue=jaw,full_issue=full)

def collect(prefix,ids,save):
    guard=Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)
    logs=[]
    for i in ids:
        folder=Path(f'runs/{prefix}-{i}')
        rows=list(paths(i,folder,guard)); logs.extend(rows)
        total=sum(v['moving'] for v in rows)
        print(i, 'legs',len(rows),'arm',total,'bad',[(k,dict(Counter(v[k] for v in rows if v[k]))) for k in ('arm_issue','jaw_issue','full_issue')])
        print('first:',next((x for x in rows if x['arm_issue'] or x['jaw_issue'] or x['full_issue']),None))
    guard.close()
    print('max_step_mm',np.max(-np.diff(gaps))*1000)
    if save:
        from series_ids import by_prefix
        dst=by_prefix[prefix].path; dst.mkdir(exist_ok=True)
        write(dst/'margins.csv',logs)
    return logs

if __name__=='__main__':
    early='early' in sys.argv; prefix,ids=('final',range(511,516)) if early else ('trial',range(630,635))
    partial=[int(x) for x in sys.argv[1:] if x.isnumeric()]
    collect(prefix,partial or ids,not partial)
