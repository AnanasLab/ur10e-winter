from run import *
from paths import A as east,C as north,F as west, D as outer
from motion import rest,blocked

def visit(e,q):
    start=e.tick
    while True:
        o=step(e)
        if e.tick-start>750 or o['motion_blocked']:raise ValueError((q,e.controller.why))
        if np.max(abs(o['q']-q))<.0004 and np.max(abs(o['dq']))<.002:break
        e.capture_enabled=False;e.step(q,.075,elapsed=.025)
    t=e.tick*.008
    while o['frames']['wrist']['capture']<t:
        e.capture_enabled=True;e.step(q,.075,elapsed=.025);o=step(e)
    return o

if __name__=='__main__':
 with Env(engine='isaac',quality='rtx-speed',camera_hz=4) as e:
    for arg in sys.argv[1:]:
        task=make('ornaments',int(arg));e.reset(task.props());task.attach(e)
        prior=rest
        for label,q in [('east',east),('north',north),('',east),('',rest),('outer',outer)]:
            assert not blocked(prior,.075,q,.075);o=visit(e,q);prior=q
            if not label:continue
            print(arg,label,o['time'],flush=True)
            with open(A/f'data/view-{arg}-{label}.pkl','wb') as f:pickle.dump((o,reference(e),None),f,protocol=5)
