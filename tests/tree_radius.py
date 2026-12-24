"""One-layer feasibility and boundary checks. No robot motion in these fixtures."""
import sys
import json
import numpy as np
from sorbonne_control import Env
from sorbonne_control.gifts import TREE_SCORE_RADIUS
from sorbonne_control.layout import pose, INV, FLOOR, outline, RADIUS, target_center
from sorbonne_control.tasks import make


def sector(s, r):
    # Assign the footprint a disjoint angular interval around the trunk.
    a = np.deg2rad(np.arange(360))[:,None]
    p = outline(s['form'],tuple(s['size']))
    x = r + np.cos(a)*p[:,0]-np.sin(a)*p[:,1]
    y = np.sin(a)*p[:,0]+np.cos(a)*p[:,1]
    t = np.arctan2(y,x)
    widths = np.ptp(t,axis=1)
    widths[x.min(1)<.077] = np.inf  # 74 mm base and 3 mm clearance
    i = widths.argmin()
    return widths[i], a[i,0], t[i].min()


def pack(task):
    gifts = task.props()[:-1]
    center = target_center('tree',task.seed)
    for r in (.135,.140,.144,.147,.149):
        arcs = [sector(s,r) for s in gifts]
        gap = (2*np.pi-sum(w for w,_,_ in arcs))/len(arcs)
        if gap < .009:
            continue
        for start in np.deg2rad(np.arange(0,360,3)):
            theta = start
            for s,(w,angle,lo) in zip(gifts,arcs):
                a = theta-lo
                xy = center + r*np.array([np.cos(a),np.sin(a)])
                s['pose'] = pose(*xy,s['size'][2]/2+.00025,a+angle)
                T = INV @ s['pose']
                p = outline(s['form'],tuple(s['size'])) @ T[:2,:2].T + xy
                if (p.min(0)<FLOOR[:2]+.002).any() or (p.max(0)>FLOOR[2:]-.002).any():
                    break
                theta += w+gap
            else:
                return r
    raise ValueError(f'No disjoint sectors found for seed {task.seed}')


def check(env,task):
    env.reset(task.props())
    task.attach(env)
    result = task.finish(env)
    objects = env.scene.truth['objects']
    local = np.linalg.inv(objects[task.mode]['pose'])
    result['centers_mm'] = {k:np.round((local@objects[k]['pose'])[:2,3]*1000,3).tolist()
                            for k in task.names}
    print(json.dumps(result),flush=True)
    return result


def boundary(env):
    assert TREE_SCORE_RADIUS == .15 and RADIUS == .2
    for mode,seed in [('tree',0),('gifts',1)]:
        task = make(mode,seed)
        center = target_center('tree',seed)
        for s,dx in zip(task.props(),[.149,-.151]):
            s['pose'] = pose(*(center+[dx,0]),s['size'][2]/2+.00025,np.pi/2)
        result = check(env,task)
        assert result['counted']==['gift1'] and result['reasons']['gift2']==['outside']
    # Unchanged ring rule measures the entire footprint, up to 200 mm.
    task = make('ring',0)
    s = task.props()[0]
    s['pose'] = pose(*(target_center('ring',0)+[.122,0]),s['size'][2]/2+.00025)
    assert check(env,task)['counted']==['gift1']


if __name__ == '__main__':
    with Env(engine=sys.argv[1],quality='off') as env:
        boundary(env)
        for seed in range(int(sys.argv[2])):
            task = make('tree',seed)
            pack(task)
            assert check(env,task)['score']==7
