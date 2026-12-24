from testslant import *
from sorbonne_control import Env
from scenarios import make
from sorbonne_control.gifts import TREE_SCORE_RADIUS
from sorbonne_control.control import *
from rig import extrinsics,profile
import time
assert TREE_SCORE_RADIUS==.15

def fast(way):
    p=INV@fk(way,0)['tcp'];m=np.maximum(np.abs(np.diff(way,axis=0)).max(1),.01);dt=np.maximum(2.4*m,np.sqrt(2.25*m))
    dt=np.maximum(dt,np.diff(np.r_[0.,times(way,.32)])*.34)
    t=times(way,np.where((p[1:,2,3]<.07)&(p[:-1,2,3]<.07),.13,.32));dt=np.maximum(dt,1.58*np.linalg.norm(np.diff(p[:,:3,3],axis=0),axis=1)/np.where((p[1:,2,3]<.07)&(p[:-1,2,3]<.07),.13,.32));return np.cumsum(np.ceil(dt/.008))*.008

def check(seed,env,g):
 o,truth=load(seed,('left','right'));t=treetop(o);print('seed',seed,mm(t));occ=[];tried=[];ts=0
 for side in (-1,1):
    gifts=look(scan(seed,side,o),t,side)
    for cost,p,goal,a,b in sorted(proposals(gifts,t,side,occ,tried),key=lambda a:a[0]):
        if any(norm(p-z)<.065 for z in tried):continue
        idx=np.argmin([norm(z[:2,3]-p)for _,_,z in truth[:-1]]);k,s,h=truth[idx]
        if norm(p-h[:2,3])>.026:continue
        for opt,w,q in g.choices(a,b,side,t):
            if w or max(abs(opt[1]),abs(opt[3]))<.18:continue
            d=(b-a)/norm(b-a);n=np.array([-d[1],d[0]])
            print('TEST',seed,idx,k,mm(s),mm(p),mm(goal),mm(b),opt,'gap',mm(clear(q,t)),end=' ')
            if env is None:print();tried.append(p);break
            way=np.vstack((Q0,q));tm=fast(way)
            task=make('tree',seed);env.reset(task.props());task.attach(env);env.capture_enabled=False
            try:
                env.set_target(Q0,WIDTH);env.advance(110);env.stop()
                env.follow_trajectory([(u,v,WIDTH)for u,v in zip(tm,q)])
            except Exception as e:print(e);env.scene.monitor=None;tried.append(p);break
            while len(env.path) and not task.terminal:env.advance()
            result=task.finish(env);objs=env.scene.truth['objects'];off=(INV@objs[task.names[idx]]['pose'])[:2,3];tr=(INV@objs['tree']['pose'])[:2,3]
            print('dist',mm(norm(off-tr)),'lead',mm(d@(off-b)),'lat',mm(n@(off-b)),'tilt',round(result['max_tree_tilt_deg'],2),result['counted'],'tree',mm(tr-truth[-1][-1][:2,3]),'contacts',list(set(tuple(x) for a,x in env.contact_events if ('tree' in x or task.names[idx] in x) and 'working_surface' not in x)),flush=True)
            tried.append(p);break
if __name__=='__main__':
 import os
 g=Route()
 if os.environ.get('DRY'):
    for i in sys.argv[1:]:check(int(i),None,g)
 else:
    with Env(engine='isaac',quality='off') as env:
        for seed in sys.argv[1:]:check(int(seed),env,g)
 g.close()
