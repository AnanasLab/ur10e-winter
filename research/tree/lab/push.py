from data import *
from motion import *
from sorbonne_control import Env
from scenarios import make
from sorbonne_control.control import *
import time

def probe(seed, env=None):
 o,truth=load(seed,())
 ctr=truth[-1][2][:2,3]
 guard=Guard()
 for idx,(k,s,t) in enumerate(truth[:-1]):
    p=t[:2,3];L=np.linalg.norm(ctr-p);d=(ctr-p)/L
    a=p-.094*d;b=ctr-.218*d
    print(seed,idx,k, [round(x*1000) for x in p],end=' ')
    if max(abs(a)/[.63,.24])>1:print('edge');continue
    for flip in (1,-1):
        q,ok=stroke(a,b,flip)
        if not ok.all():continue
        way=np.vstack((Q0,q));m=np.max(np.abs(np.diff(way,axis=0)),1)
        if m[1:].max()>1.:continue
        why=[guard.path(target(v,WIDTH),target(w,WIDTH)) for v,w in zip(way,way[1:])];
        if any(why):continue
        path=np.linspace(way[:-1],way[1:],50).reshape(-1,6)
        tc=INV@fk(path,0)['tcp'];r=np.linalg.norm(tc[:,:2,3]-ctr,axis=1)
        near=(r<.245) & (tc[:,2,3]>.058)& (tc[:,2,3]<.52)
        if near.any():continue
        z=tc[:,2,3].min()
        tm=times(way,np.r_[[.34,.26],np.repeat(.135,len(q)-4),[.21,.27]])
        print('plan',flip,round(tm[-1],1),round(z*1000),end=' ')
        if env is None:break
        task=make('tree',seed);env.reset(task.props());task.attach(env)
        try:
            env.set_target(Q0,WIDTH);env.advance(110);env.stop()
            env.follow_trajectory([(u,v,WIDTH)for u,v in zip(tm,q)])
        except Exception as e:print(e);env.scene.monitor=None;break
        print('start',end=' ')
        pts=[];j=1
        while len(env.path) and not task.terminal:
            env.advance()
            if env.tick%25==0:
                x=(INV@env.scene.truth['objects'][task.names[idx]]['pose'])[:2,3]
                if np.linalg.norm(x-p)>.005:pts.append(np.round([d@(x-p)*1000,np.array([-d[1],d[0]])@(x-p)*1000]).astype(int).tolist())
        result=task.finish(env);objs=env.scene.truth['objects'];off=(INV@objs[task.names[idx]]['pose'])[:2,3]-ctr
        print('dist',round(np.linalg.norm(off)*1000),'tilt',round(result['max_tree_tilt_deg'],2),result['counted'], 'path',pts[::2],end=' ')
        break
    print()
 guard.close()
if sys.argv[1]=='plan':
 for seed in sys.argv[2:]:probe(int(seed))
else:
 with Env(engine='isaac',quality='off') as env:
    for seed in sys.argv[1:]:probe(int(seed),env)
