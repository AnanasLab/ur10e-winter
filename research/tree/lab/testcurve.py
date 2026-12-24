from reasons import *
from curve import *
from time import perf_counter
from itertools import product
import os


def geom(item,d):
    p,sz,theta,area=item
    fill=area*4.e-6/sz.prod();radius=np.clip(.46*sz.mean(),.036,.068)
    lead=np.clip(sz.min()*.29+.0325,.049,.067)
    if fill<.69:lead-=.007
    if sz.max()>.148:lead+=.005
    h=np.array([np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))]);c=abs(h@d)
    ext=(c*sz[0]+np.sqrt(max(0,1-c*c))*sz[1])*.5
    distance=np.clip(ext-.035*max(0,.95-fill),lead-.013,.112)
    return radius,lead,distance


def routes(item,tree,side,obs,angles,turns=(0,22,-22,36,-36)):
    p,sz,theta,area=item
    dist=norm(p-tree)
    fill=area*4.e-6/sz.prod()
    if dist<.207 or sz.min()<.040 or sz.min()>.15:return
    for deg in angles:
        rad=np.deg2rad(deg);u=np.array([side*np.cos(rad),np.sin(rad)])
        goal=tree+.134*u;d=(goal-p)/norm(goal-p)
        for turn in turns:
            (a,b),(d0,d1)=curve(p,goal,side,0,turn)(2)
            r,lead,ext=geom(item,d0)
            available=min(((np.array([.640,.259])-.026*np.abs(d0[::-1])+np.sign(d0)*p)/np.maximum(abs(d0),1e-6)))
            if available<ext+.006:continue
            start=min(available,ext+.027)
            path=curve(p,goal,side,lead,turn,start-lead)
            xy,n=path(9);a,b=xy[0],xy[-1];payload=xy+n*lead
            if norm(b-tree)<.173 or np.max(norm(payload[1:]-payload[:-1],axis=1))>.088 or d1@u>-.30:continue
            gap=.06
            for pos,z in obs:
                m=min(norm(payload-pos,axis=1).min()-r,norm(xy-pos,axis=1).min()-.035)-z
                gap=min(gap,m)
            if gap<-.012:continue
            cost=.27*dist+.25*(1+u@d1)+.09*(1+u@d)+.003*abs(turn)+.22*max(0,sz.max()/sz.min()-1.53)+2.4*max(0,.022-gap)+.10*max(0,.77-fill)+max(0,ext+.026-start)*3
            yield cost,deg,turn,path,goal,r


def test(g,env,seed,side,tree,gifts,truth):
    print(seed,mm(tree),side,flush=True)
    count=0
    for i,item in enumerate(gifts):
        p,sz,theta,area=item;idx=np.argmin([norm(v[:2,3]-p)for _,_,v in truth[:-1]]);k,dim,t=truth[idx]
        if norm(p-t[:2,3])>.03:continue
        obs=[(v[0],size(v))for j,v in enumerate(gifts)if i!=j]
        print('%6s %3d %s %s'%(k,idx,str(mm(p)).ljust(14),str(mm(sz)).ljust(12)),end=' ')
        tests=sorted(routes(item,tree,side,obs,(-48,-38,-30,-24,-17,-10,0,14,27,42,55,66,74,81),turns=(24,36,-24,-36)),key=lambda a:(a[0]+.003*min(abs(a[1]-v) for v in (-48,70))))
        if not tests:print('blocked');continue
        for ix,(cost,deg,turn,gen,goal,r) in enumerate(tests[:24]):
            result=next(seek(g,gen,side,tree),None)
            if result is None:continue
            opt,way=result
            xy,d=gen(2);print('after',ix,'deg',deg,'turn',turn,'to',mm(goal),mm(xy),opt,end=' ')
            if env is None:print();count+=1;break
            q=wrap(g,way,side,tree);way=np.vstack((Q0,q));tm=np.diff(np.r_[0.,times(way)])
            tp=(INV@fk(way,0)['tcp'])[:,2,3];tm*=np.where((tp[:-1]<.075)&(tp[1:]<.075),.70,.30);tm=np.cumsum(np.ceil(tm/.008))*.008
            task=make('tree',seed);env.reset(task.props());task.attach(env);env.capture_enabled=False
            try:
                env.set_target(Q0,WIDTH);env.advance(110);env.stop()
                env.follow_trajectory([(u,v,WIDTH)for u,v in zip(tm,q)])
            except Exception as e:print(e);env.scene.monitor=None;break
            while len(env.path) and not task.terminal:env.advance()
            result=task.finish(env);objs=env.scene.truth['objects'];off=(INV@objs[task.names[idx]]['pose'])[:2,3];tr=(INV@objs['tree']['pose'])[:2,3]
            print('r',mm(norm(off-tr)),'lead',mm(d[-1]@(off-xy[-1])),'miss',mm(off-goal),'tilt',round(result['max_tree_tilt_deg'],2),result['counted'],'tree',mm(tr-truth[-1][-1][:2,3]),'contacts',list(set(tuple(x) for a,x in env.contact_events if ('tree' in x or task.names[idx] in x) and 'working_surface' not in x)),flush=True)
            count+=len(result['counted']);break
        else:print('fail',len(tests))
    return count

def batch(env):
    g=Routes();cnt=[];t0=perf_counter()
    for seed in list(map(int,sys.argv[1:])) or [40,47,108,116,41,43,50,106,120,121,122,123]:
        cnt.append(sum(test(g,env,seed,*s)for s in scene(seed)))
        print('count',seed,cnt[-1],round(np.mean(cnt),2),round(perf_counter()-t0,1),flush=True)
    g.close()
if __name__=='__main__':
 if os.getenv('ISAAC'):
    from sorbonne_control import Env
    from scenarios import make
    from sorbonne_control.gifts import TREE_SCORE_RADIUS
    assert TREE_SCORE_RADIUS==.15
    with Env(engine='isaac',quality='off') as env:batch(env)
 else:batch(None)
