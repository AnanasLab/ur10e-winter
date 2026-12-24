from motion import Q0,Routes, WIDTH, clear, times, INV, fk
from kin import ik
import numpy as np
from numpy.linalg import norm


def poses(xy,d,b,r,f):
    # Tilt independently along and across the push, preserving its front plane.
    b,r,f=np.broadcast_arrays(b,r,f)
    x=np.r_[-d[1],d[0],0.];y=np.r_[d,0.];z=np.array([0.,0.,1.])
    sb,cb,sr,cr=[a[...,None] for a in (np.sin(b),np.cos(b),np.sin(r),np.cos(r))]
    h=cb*y+sb*z;v=sb*y-cb*z
    rot=np.stack(((cr*x-sr*v)*f[...,None],h*f[...,None],cr*v+sr*x),-1)
    low=.006+(.016*cr+.032*abs(sr))*cb+.014*abs(sb)
    p=xy-(.010*sr+.0017*f[...,None])*x[:2]
    return np.concatenate((p,low),-1),rot


def bounds(a,d,side):
    x=np.array([-d[1],d[0]])
    w=np.clip((a-[side*.414,.016])/[.425,.49],[-.65,-.48],[.65,.42]);r=np.clip(w@x,-.34,.34);b=np.clip(w@d,-.58,.27)
    return b,r


def angs(a,b,side,tree,debug=False):
    d=(b-a)/norm(b-a)
    x=np.array([-d[1],d[0]])
    p,t=bounds(a,d,side)
    init=[(p,t),(-.21,0.),(.12,0.),(-.43,0.),(p-.165,t),(.22,t),(-.52,t),(-.63,0.),(p,t*.42),(p-.05,t+.08*np.sign(t))]
    # Choose the slope of the wrist by the end position. Stay on our own side of the tree.
    z=b-[side*.455,.014];r=np.clip(z@x/.34,-.365,.365)
    final=[(.64,0.),(.76,0.),(.54,0.),(.67,r),(.76,r),(.56,r),(.68,-.29),(.68,.29),(.84,-.21),(.84,.21),(.58,-.38),(.58,.38)]
    return init,final


def input_path(a,b,side,firm,s,e):
    d=(b-a)/norm(b-a)
    n=max(4,int(np.ceil(norm(b-a)/.062)),int(np.ceil(norm(np.subtract(e,s))/.161)))
    alpha=np.linspace(0,1,n+1)[:,None]
    p,w=poses(a+alpha*(b-a),d,*(s+alpha*np.subtract(e,s)).T,firm)
    return np.vstack((p[0]+[0,0,.135],p)),np.vstack((w[:1],w))


def possible(g,a,b,side,tree,debug=False):
    d=(b-a)/norm(b-a)
    s,e=angs(a,b,side,tree)
    for f in (1,-1):
        p,r=poses(a,d,*np.array(s).T,f);t,w=poses(b,d,*np.array(e).T,f)
        q,ok=ik(np.vstack((p+[0,0,.135],p,t)),np.vstack((r,r,w)))
        stops=[]
        for j in np.flatnonzero(ok[2*len(s):]):
            v=q[2*len(s)+j];path=np.vstack((v,v))
            if g.fail(path) or clear(path,tree)<.006: continue
            stops.append(j)
        if debug:print('end',f,[tuple(np.round(e[i],2).tolist()) for i in stops]);
        if not stops:continue
        starts=[]
        for i in np.flatnonzero(ok[:2*len(s)].reshape(2,-1).all(0)):
            path=np.vstack((g.look[side],q[i],q[i+len(s)]))
            if clear(path,tree)<.006 or g.fail(path):continue
            starts.append(i)
        if debug:print('start',f,[tuple(np.round(s[i],2).tolist()) for i in starts]);
        if not starts:continue
        pairs=sorted([(i,j)for i in starts for j in stops],key=lambda ij:ij[1]*.015+abs(s[ij[0]][1])*.64+abs(e[ij[1]][1])*.72+abs(s[ij[0]][0]-.12)*.11+.007*ij[0])
        for k in range(0,min(16,len(pairs)),6):
            pack=pairs[k:k+6];paths=[input_path(a,b,side,f,s[i],e[j]) for i,j in pack]
            seg,ok=ik(np.vstack([v[0]for v in paths]),np.vstack([v[1]for v in paths]))
            for (p,r),(i,j) in zip(paths,pack):
                q,valid=seg[:len(p)],ok[:len(p)];seg,ok=seg[len(p):],ok[len(p):];
                if not valid.all() or abs(np.diff(q,axis=0)).max()>1.:continue
                if clear(q,tree)<.006 or g.fail(q):continue
                path=np.vstack((g.look[side],q))
                yield (*np.round([*s[i],*e[j]],2).tolist(),f),path


def wrap(g,way,side,tree):
    # Reverse out, raising the hand when possible.
    x=(INV@fk(way,0)['tcp'])[:,:3,3]
    for j in range(len(way)-2,2,-1):
        if norm(x[j,:2]-tree)<.319:continue
        r=(INV@fk(way[j],0)['tcp'])[0,:3,:3]
        q,ok=ik(x[j]+[0.,0.,.135],r)
        if not ok[0]:continue
        leave=np.vstack((way[j],q,g.look[side]))
        if clear(leave,tree)>.006 and not g.fail(leave):return np.vstack((way,way[-2:j-1:-1],leave[1:]))
    return np.vstack((way,way[-2::-1]))
