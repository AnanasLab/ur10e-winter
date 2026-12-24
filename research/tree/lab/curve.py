from motion import *


def poses(xy,d,b,r,f):
    # Normal to the paddle points forward; pitch and roll are independent.
    b,r,f=np.broadcast_arrays(b,r,f)
    y=np.column_stack((d,np.zeros(len(d)))) if d.ndim==2 else np.r_[d,0.]
    x=np.cross(Z,y)
    sb,cb,sr,cr=[a[...,None] for a in (np.sin(b),np.cos(b),np.sin(r),np.cos(r))]
    h=cb*y+sb*Z;v=sb*y-cb*Z
    rot=np.stack(((cr*x-sr*v)*f[...,None],h*f[...,None],cr*v+sr*x),-1)
    low=.010+(.016*cr+.032*abs(sr))*cb+.014*abs(sb)
    p=xy-(.010*sr+.0017*f[...,None])*x[...,:2]
    return np.concatenate((p,low),-1),rot


def slopes(point,d,side,end):
    x=np.array([-d[1],d[0]])
    if end:
        z=point-[side*.455,.014];r=np.clip(z@x/.34,-.365,.365)
        return np.array([(.64,0.),(.76,0.),(.54,0.),(.67,r),(.76,r),(.56,r),(.68,-.29),(.68,.29),(.84,-.21),(.84,.21),(.58,-.38),(.58,.38),(.80,r),(.70,.45),(.70,-.45),(.72,.18),(.72,-.18),(.9,.38),(.9,-.38),(.91,0),(.86, .51),(.86,-.51)])
    p,t=bounds(point,d,side)
    return np.array([(p,t),(-.21,0.),(.12,0.),(-.43,0.),(p-.165,t),(.22,t),(-.52,t),(-.63,0.),(-.65,t),(-.49,t*.55),(.39,t),(p,t*.42),(p-.05,t+.08*np.sign(t)),(-.72,.24),(-.72,-.24),(-.36,.3),(-.36,-.3),(-.57,-.15),(-.57,.15),(.12,-.38),(.12,.38)])


def curve(p,goal,side,lead,turn,extra=0):
    # Last half of a push follows a quadratic arc, keeping the payload in front.
    v=goal-p;l=norm(v);d=v/l
    u=np.array([-d[1],d[0]])
    step=np.tan(np.deg2rad(turn))*side*u
    def generate(m):
        a=np.linspace(0,1,m)[:,None]
        gift=p+a*v+(a**3-a)*l*step*.5
        n=d+(3*a*a-1)*step*.5
        n/=norm(n,axis=1)[:,None]
        xy=gift-(lead+extra*np.maximum(0,1-a*4))*n
        return xy,n
    return generate


def seek(g,gen,side,tree,debug=False):
    (a,b),(d0,d1)=gen(2)
    s=slopes(a,d0,side,False);e=slopes(b,d1,side,True)
    fs=np.array([1,-1]);P0,R0=poses(a,d0,*np.tile(s,(2,1)).T,fs.repeat(len(s)))
    P1,R1=poses(b,d1,*np.tile(e,(2,1)).T,fs.repeat(len(e)))
    q,ok=ik(np.vstack((P0+[0,0,.135],P0,P1)),np.vstack((R0,R0,R1)))
    q0=q[:len(P0)*2].reshape(2,-1,6).transpose(1,0,2);q1=q[len(P0)*2:]
    good0=ok[:len(P0)*2].reshape(2,-1).all(0);good1=ok[len(P0)*2:]
    end=np.flatnonzero(good1 & (clearances(q1,tree)>.006))
    ends=[j for j in end if not g.guard.path(target(q1[j],WIDTH),target(q1[j],WIDTH))]
    if debug:print('end',[(int(j//len(e)),np.round(e[j%len(e)],2).tolist())for j in ends][:4]);
    if not ends:return
    order=np.argsort(np.tile(abs(s[:,1])*.60+abs(s[:,0]-.09)*.15+.006*np.arange(len(s)),2))
    candidates=[]
    for k in (0,1):
        indices=[j for j in ends if j//len(e)==k]
        if not indices:continue
        starts=[]
        for i in order:
            if i//len(s)!=k or not good0[i]:continue
            path=np.vstack((g.look[side],q0[i]))
            if g.fail(path) or clear(path,tree)<.006:continue
            starts.append(i%len(s))
            if len(starts)>=3:break
        if debug:print('start',k,[np.round(s[i],2).tolist() for i in starts]);
        if not starts:continue
        for i in starts:
            for j in indices:
                j%=len(e)
                candidates.append((.07*k+j*.009+abs(s[i,1])*.55+abs(e[j,1])*.72+abs(s[i,0]-.09)*.15+.006*i,i,j,1-2*k))
        if len(candidates)>2:break
    candidates.sort()
    m=max(5,int(np.ceil(norm(b-a)/.059))+1,int(1+np.ceil(np.arccos(np.clip(d0@d1,-1,1))/.14)))
    for k in range(0,min(24,len(candidates)),6):
        pack=candidates[k:k+6];paths=[]
        for _,i,j,f in pack:
            n=max(m,int(np.ceil(norm(e[j]-s[i])/.155))+1)
            xy,d=gen(n)
            v,w=poses(xy,d,*np.linspace(s[i],e[j],n).T,f)
            paths.append((np.vstack((v[0]+[0,0,.135],v)),np.vstack((w[:1],w))))
        seg,ok=ik(np.vstack([v for v,w in paths]),np.vstack([w for v,w in paths]))
        for (v,w),(_,i,j,f) in zip(paths,pack):
            q,valid=seg[:len(v)],ok[:len(v)];seg,ok=seg[len(v):],ok[len(v):]
            if not valid.all() or abs(np.diff(q,axis=0)).max()>1.:continue
            if g.fail(q) or clear(q,tree)<.006:continue
            yield (*np.round([*s[i],*e[j]],2).tolist(),f),np.vstack((g.look[side],q))
def clearances(q, tree):
    path = q
    arm = fk(path,0)
    t = INV @ arm['tcp']
    p = t[:,:3,3] - np.r_[tree,0.]
    z = t[:,:3,2]
    y = t[:,:3,1]
    x = t[:,:3,0]
    def gap(v, radius):
        h = v[:,2]
        a = np.interp(h,[.0,.084,.114,.137,.166,.212,.314,.455,.54,.63,.66],
                       [.076,.076,.155,.237,.237,.216,.19,.143,.065,.022,0])
        return np.hypot(*v[:,:2].T) - a - radius
    # Gripper, camera housing, wrist joints, and the length of the forearm.
    v = p-.135*z
    errs = [gap(p-.130*z,.035), gap(p-.198*z,.051), gap(p-.22*z-.095*y,.03)]
    for side in (-1,1):
        errs.extend((gap(p-.082*z+side*.057*x,.016),gap(v+side*.055*x,.018),
                     gap(p-.222*z-.10*y+side*.045*x,.023)))
    elbow, w1, w2, w3 = [(INV@arm[k+'_link'])[:,:3,3]-np.r_[tree,0.] for k in ('forearm','wrist_1','wrist_2','wrist_3')]
    for a,b,n,r in ((elbow,w1,10,.055),(w1,w2,4,.052),(w2,w3,4,.052)):
        errs.extend(gap(a+(b-a)*s,r) for s in np.linspace(0,1,n))
    # Allow for the bundle exiting the forearm, then sagging towards the plate.
    fa,pl = INV@arm['forearm_link'],INV@arm['tool0']
    a = (fa@[.071,-.087,.507,1.])[:,:3] - np.r_[tree,0.]
    b = (pl@[.109,-.078,-.003,1.])[:,:3] - np.r_[tree,0.]
    for t in (0.,.3,.6,1.):
        wire = (1-t)*a+t*b-.28*t*(1-t)*Z
        errs.append(gap(wire,.010))
    return np.min(errs,axis=0)
