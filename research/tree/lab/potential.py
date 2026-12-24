from testslant import *
from sorbonne_control.control import Guard

def forecast(g,t,side,deg,ds,rad=.195,detail=False):
 c=np.radians(deg);p=t+rad*np.array([side*np.cos(c),np.sin(c)])
 vals=[];errs=Counter()
 for a in ds:
    th=np.radians(a);d=np.array([-side*np.cos(th),-np.sin(th)])
    v=np.mgrid[.44:.99:.09,-.48:.49:.12,-1:2:2].reshape(3,-1);pts,r=poses(p,d,*v);pts[:,2]+=.004
    q,valid=ik(pts,r)
    opts=[]
    for i in np.flatnonzero(valid):
        u=q[i];w=g.fail([u,u]);
        if w:errs[w]+=1;continue
        diff=clear(np.array([u,u]),t)
        if diff<.006:errs['gap']+=1;continue
        opts.append((int(round(v[0,i]*100)),int(round(v[1,i]*100)),int(v[2,i]),int(round(diff*1e3))))
    if opts:vals.append((a,min(opts,key=lambda x:abs(x[0]-64)+abs(x[1])+abs(x[2]-1))))
 if detail:print(deg,mm(p),vals or errs.most_common(2),flush=True)
 else:print('%4d'%deg,''.join(' .' if not any(k==z for z,b in vals) else '%2d'%min((9,abs(next(b[1] for z,b in vals if k==z))//10)) for k in ds),flush=True)

g=Route();g.guard.close();g.guard=Guard(stand_margin=.005,self_margin=.007)
for side in (-1,1):
 t=np.array([.0,-.071]);print('side',side,'angle=>',list(range(-70,101,10)))
 for deg in range(-65,96,10):forecast(g,t,side,deg,range(-70,101,10))
g.close()
