from data import *
from motion import *
from sorbonne_control import Env
from scenarios import make
from sorbonne_control.gifts import TREE_SCORE_RADIUS
from sorbonne_control.control import *
from rig import extrinsics,profile
import time
assert TREE_SCORE_RADIUS==.15

def mm(v):return (np.array(v)*1000).round().astype(int).tolist()
def probe(seed, env, g):
 o,truth=load(seed,());ctr=truth[-1][2][:2,3]
 for idx,(k,s,t) in enumerate(truth[:-1]):
    p=t[:2,3];L=np.linalg.norm(ctr-p);d=(ctr-p)/L;n=np.array([-d[1],d[0]]);side=int(np.sign(p[0]));a=p-.092*d;b=ctr-.196*d
    print('TEST',seed,idx,k,mm(s),mm(p),end=' ')
    if max(abs(a)/[.64,.26])>1:print('edge');continue
    for opt,w,q in g.choices(a,b,side,ctr):
        if w:continue
        way=np.vstack((Q0,q));tm=times(way,np.r_[[.34,.34,.21],np.repeat(.14,len(q)-6),[.16,.23,.34]])
        print('plan',opt,round(tm[-1],1),round(clear(q,ctr)*1e3),end=' ')
        task=make('tree',seed);env.reset(task.props());task.attach(env);env.capture_enabled=False
        try:
            env.set_target(Q0,WIDTH);env.advance(110);env.stop()
            env.follow_trajectory([(u,v,WIDTH)for u,v in zip(tm,q)])
        except Exception as e:print(e);env.scene.monitor=None;break
        while len(env.path) and not task.terminal:env.advance()
        result=task.finish(env);objs=env.scene.truth['objects'];off=(INV@objs[task.names[idx]]['pose'])[:2,3];tr=(INV@objs['tree']['pose'])[:2,3]
        print('dist',mm(np.linalg.norm(off-tr)),'lead',mm(d@(off-b)),'lat',mm(n@(off-b)),'tilt',round(result['max_tree_tilt_deg'],2),result['counted'],'tree',mm(tr-ctr),'contacts',list(set(tuple(x) for a,x in env.contact_events if ('tree' in x or task.names[idx] in x) and 'working_surface' not in x)),end=' ')
        break
    print(flush=True)
with Env(engine='isaac',quality='off') as env:
    g=Routes()
    for seed in sys.argv[1:]:probe(int(seed),env,g)
    g.close()
