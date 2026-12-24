"""Check the participant's proposed paths on Isaac frames against the geometric controller with tighter numerical limits. No backend I/O."""
from data import *
from agent import choose,look,mm
from motion import *
from sorbonne_control.control import Controller,DT,poses
from sorbonne_control.environment import plan
from sorbonne.model import gap,angle
from time import perf_counter
from contextlib import redirect_stdout
import io
GAPS=np.array([gap(poses(np.r_[Q0,angle(i)])) for i in range(256)])
w=GAPS[np.argmin(abs(GAPS-WIDTH))]

def paths(seed,routes):
    start=Q0
    o,tr=load(seed,('left','right'));t=treetop(o);tried=[];occ=[]
    for side in (-1,1):
        seq=np.vstack((start,routes.look[side])) if side<0 else np.vstack((start,Q0,routes.look[side]))
        yield side,0,seq
        gifts=look(scan(seed,side,o),t,side)
        for j in range(1,8):
            with redirect_stdout(io.StringIO()):s=choose(routes,gifts,t,side,occ,tried)
            if s is None:break
            qs,p,b,r=s
            yield side,j,qs
            tried.append(p);occ.append((b,r));gifts=[g for g in gifts if norm(g[0]-p)>.059]
        start=routes.look[side]

def validate(qs,ctrl):
    t=times(qs);ctrl.reset(target(qs[0],w))
    start=perf_counter()
    u=np.array(plan(ctrl,[(a,b,0.)for a,b in zip(t,qs[1:])],hold_jaw=True))
    dt=perf_counter()-start
    v=abs(u).max();acc=abs(np.diff(u,axis=0,prepend=np.zeros((1,7)))).max()/DT
    q=ctrl.x+np.cumsum(u,axis=0)*DT
    tcp=fk(q[:,:6],0)['tcp'][:,:3,3]
    speed=norm(np.diff(tcp,axis=0),axis=1).max()/DT
    assert v<=.18 and acc<=2. and speed<=.080
    return v,acc,speed,dt,t[-1]

if __name__=='__main__':
    print('Opening',w,'DT',DT)
    g=Routes();c=Controller(guard=g.guard,reaction_s=.040);stats=[];n=0;t0=perf_counter();failed=[]
    for seed in list(map(int,sys.argv[1:])) or [40,47,108,116,41,43,50,106,120,121,122,123]:
        for side,j,q in paths(seed,g):
            try:stats.append(validate(q,c))
            except (ValueError,AssertionError)as e:print('FAILED',seed,side,j,e);failed.append((seed,side,j))
            n+=1
        print('CHECKS',seed,'ok',len(stats),'of',n,'peak',np.round(np.max(stats,axis=0),6).tolist(),round(perf_counter()-t0,2),flush=True)
    print('DONE',failed);g.close()
