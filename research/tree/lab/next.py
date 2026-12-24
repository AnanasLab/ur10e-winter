from curve import *
from agent import mm, RADIUS


def size(gift):
    return np.clip(.49*gift[1].mean(),.039,.074)


def curve(p,goal,side,lead,turn,extra=0):
    # Cubic curve of the payload. Keep both fingertips behind its tangent.
    v=goal-p
    step=.5*np.tan(np.deg2rad(turn))*side*np.stack((-v[...,1],v[...,0]),axis=-1)
    def path(m):
        a=np.linspace(0,1,m)[:,None]
        gift=p+a*v+(a**3-a)*step
        d=v+(3*a*a-1)*step
        d/=norm(d,axis=-1,keepdims=True)
        return gift-(lead+extra*np.maximum(0,1-4*a))*d,d
    return path


def proposals(gifts,tree,side,occupied,tried):
    deg,turn=np.mgrid[-52:94:8,-36:38:18].reshape(2,-1)
    rad=np.deg2rad(deg)
    unit=np.column_stack((side*np.cos(rad),np.sin(rad)))
    for i,item in enumerate(gifts):
        p,sz,theta,area=item
        dist=norm(p-tree)
        if dist<.207 or sz.min()<.041 or sz.min()>.15:continue
        if min([norm(p-q) for q in tried]+[1])<.057:continue
        obstacles=[(o[0],size(o)) for j,o in enumerate(gifts) if j!=i]+occupied
        if any(norm(p-q)<.063 for q,r in obstacles):continue
        # Support distance of the back face plus the pad overhang.
        fill=area*4.e-6/sz.prod()
        radius=size(item)
        lead=np.clip(sz.min()*.29+.033,.050,.067)
        if fill<.70:lead-=.007
        if sz.max()>.148:lead+=.006
        goal=tree+(RADIUS-.017)*unit
        path=curve(p,goal[:,None,:],side,lead,turn[:,None,None]);xy,d=path(13)
        d0,d1=d[:,0],d[:,-1]
        h=np.array([np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))])
        c=abs(d0@h)
        ext=.5*(c*sz[0]+np.sqrt(np.maximum(0,1-c*c))*sz[1])
        ext=np.clip(ext-.035*max(0,.95-fill),lead-.013,.112)
        free=(([.640,.259]-.026*abs(d0[:,::-1])+np.sign(d0)*p)/np.maximum(abs(d0),1e-6)).min(1)
        start=np.minimum(free,ext+.027)
        obj=xy+lead*d
        xy-=(start-lead)[:,None,None]*np.maximum(0,1-4*np.linspace(0,1,13))[:,None]*d
        approach=-(unit*d1).sum(1)
        valid=(norm(xy[:,-1]-tree,axis=1)>.173)&(start>ext+.006)&(approach>.31)
        gap=np.full(len(goal),.06)
        for k,(q,r) in enumerate(obstacles):
            m=np.minimum(norm(obj-q,axis=2).min(1)-radius,norm(xy-q,axis=2).min(1)-.036)-r
            gap=np.minimum(gap,m)
            valid &= m > (-.009 if k<len(gifts)-1 else -.002)
        sector=np.min(np.abs(deg[:,None]-[-34,15,66]),axis=1)
        cost=(.27*dist+.25*(1-approach)+.003*abs(turn)+.0038*sector+.23*max(0,sz.max()/sz.min()-1.53)
              +2.6*np.maximum(0,.023-gap)+.10*max(0,.77-fill)+np.maximum(0,ext+.026-start)*3)
        for j in np.flatnonzero(valid):
            gen=curve(p,goal[j],side,lead,turn[j],start[j]-lead)
            yield cost[j],p,goal[j],radius,gen,deg[j],turn[j]


def choose(routes,gifts,tree,side,occupied,tried):
    opts=sorted(proposals(gifts,tree,side,occupied,tried),key=lambda c:c[0])
    for j,(cost,p,goal,radius,path,deg,turn) in enumerate(opts):
        for opt,way in seek(routes,path,side,tree):
            q=wrap(routes,way,side,tree)
            a,b=path(2)[0]
            print('PLAN',mm(p),mm(goal),mm(a),mm(b),opt,'time',round(times(q)[-1],1),'deg',deg,'turn',turn,'after',j,'of',len(opts),flush=True)
            return q,p,goal,radius
    if opts:print('no feasible option in',len(opts),flush=True)
