"""Algebra on saved Isaac motions, not a simulator, executor or station driver.

Use the SDK path/speed probes at the public stand margins for offline comparison.
A reference leg is a rest-to-rest cubic in joint space. All braking segments on
one leg are collinear because the jaw is stationary; taking their union checks
an entire interval without having to reconstruct intermediate collisions.
"""
from pathlib import Path
import sys, json, math, time, collections
import numpy as np
from sorbonne_control.control import Guard, HOME, DT, BRAKE
from margins import feedback,pos
from audit import write


def commands(path):
    start=last=None; current=None
    for a in map(json.loads,(path/'0/decisions.jsonl').open()):
        c=a.get('command',{})
        if 'accepted' not in a or not c or 'q_target' not in c:continue
        q=np.array(c['q_target']); goal=c['gripper_width']; gap=pos(a['obs']['gripper_width'])
        if last is None:last=np.array(a['obs']['q']); start=last
        move=max(abs(last-q))>.0005
        if current is None or move or abs(goal-current['goal'])>.0001:
            if current is not None:
                current['after']=gap;yield current
            current=dict(idx=a['tick'],at_s=a['tick']/125,q=last,dest=q if move else last,move=move,gap=gap,goal=goal,after=gap,home=max(abs(q-start))<.002)
            if move:last=q
        else:current['after']=gap
    if current is not None:yield current


def at_speed(g,x,y):
    # Mirror duration multiplier of the untimed six-axis targets.
    v=y-x; d=max(abs(v)); dt=max(.25,1.6*d/.18,math.sqrt(6.5*d/2))
    reps=0; base=dt
    while True:
        steps=math.ceil(dt/DT-1.e-10)
        t=np.arange(steps+1)/steps
        s=t*t*(3-2*t)
        rate=np.diff(s)/DT
        assert np.max(rate)*d<=.18+1e-8 and np.max(np.abs(np.diff(np.r_[0.,rate,0.])))*d<=2*DT+1e-8
        # First test near peak, then all other ticks. No stateful motion here.
        rs=np.ascontiguousarray(s[:-1,None]*v+x);u=np.ascontiguousarray(rate[:,None]*v)
        if all(g.speed_ok(rs[k],u[k]) for k in np.argsort(-rate)):
            break
        reps+=1;dt*=1.6
        assert dt<420
    tau=d*rate/BRAKE[0]; n=np.ceil(tau/DT)
    horizon=np.where(tau<=DT,DT,DT*n*(1.-.5*(n-1)*DT/tau))
    sb=max(s[:-1]+rate*(.024+2*DT+horizon))
    over=max(0.,sb-1.)
    return base,(steps+1)*DT,reps,over*d,g.path(x,y),g.path(y,y+v*over)


def check(g,folder):
    seed=int(folder.name.split('-')[-1]); score=json.loads((folder/'0/result.json').read_text())
    star=0; first_inspect=None; dt=0.; records=[];phase='star'; started=time.monotonic()
    for i,c in enumerate(commands(folder)):
        a,b,cmd=c['gap'],c['after'],pos(c['goal'])
        x=feedback(c['q'],a);y=feedback(c['dest'],a)
        moving=c['move']
        if moving:
            ref,slow,reps,over,issue,brake=at_speed(g,x,y)
        else:ref=slow=over=0.;reps=0;issue=brake=''
        jaw=g.path(y,feedback(c['dest'],b)) if abs(a-b)>1 else ''
        # If both encoder readings still show the same nonzero grasp under
        # a held-close request, the physical controller suppresses re-closing.
        hold=cmd>=a and abs(a-b)<2 and c['goal']==0 and a<253
        full=g.path(y,feedback(c['dest'],cmd)) if abs(a-cmd)>1 and not hold else ''
        dt+=slow
        records.append(dict(seed=seed,leg=i,at_s=c['at_s'],stage=phase,moving=int(moving),pos_before=a,pos_target=cmd,pos_after=b,
            joint_s=round(ref,6),joint_tcp_s=round(slow,6),times_scaled=reps,brake_extra_mrad=round(over*1e3,6),arm_issue=issue,brake_issue=brake,jaw_issue=jaw,full_issue=full))
        if moving and not star and c['home']:star=dt;phase='ball'
    issues=collections.Counter(k for r in records for k in ('arm_issue','brake_issue','jaw_issue','full_issue') if r[k])
    total=lambda k:sum(r[k] for r in records)
    print(seed, 'moves', total('moving'), 'joint min', round(total('joint_s'),1),'tcp adj',round(dt,1),'star',round(star,1), 'slower legs',sum(r['times_scaled']>0 for r in records), 'guard',dict(issues),'max over(mrad)',max(r['brake_extra_mrad'] for r in records),'compute_s',round(time.monotonic()-started,2),flush=True)
    return records


def collect(prefix,ids,dst=None):
    g=Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)
    logs=[r for seed in ids for r in check(g,Path(f'runs/{prefix}-{seed}'))]
    g.close()
    if dst:write(Path(dst)/'paths.csv',logs)
    return logs

if __name__=='__main__':
    prefix=sys.argv[1];lo={'trial':630,'proof':760,'final':511}[prefix]
    target={'trial':'report/second','proof':'report','final':'report/base'}[prefix]
    ids=list(map(int,sys.argv[2:]))
    if not ids:Path(target).mkdir(exist_ok=True)
    collect(prefix,ids or range(lo,lo+5),None if ids else target)
