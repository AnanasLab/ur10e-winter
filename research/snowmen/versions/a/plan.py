"""Plan one contact, transfer and release. Angular offsets given in degrees."""
from dataclasses import dataclass
import numpy as np
from arm import Q0,X,Y,Z,DEG,ry,rz,frame,tool,edge,ik,poses,target,Guard,times
from vision import HEIGHT,RAD,KEYS,support

@dataclass
class Move:
    p:object
    goal:np.ndarray
    r:np.ndarray
    w:float
    q:np.ndarray
    cost:float
    insert:bool
    def __repr__(self):return f'{self.p} -> {self.goal.round(1)} θ{np.arccos(np.clip(self.r[2,2],-1,1))/DEG:.0f} w{self.w:.1f} c{self.cost:.1f}'

def staging(p,parts,built):
    # Free space for a roll and a second observation; prefer central, well-seen sites.
    loc=np.array([[x,y] for y in [-98,-12,92,155] for x in range(-400,421,85)])
    gaps=[np.linalg.norm(loc-p.xy,axis=1)-40]
    for x in parts:
        if x is not p:gaps.append(np.linalg.norm(loc-x.xy,axis=1)-RAD[x.f])
    for x in built:gaps.append(np.linalg.norm(loc-x,axis=1)-105)
    gap=np.min(gaps,axis=0);score=np.minimum(145,gap)-.17*np.linalg.norm(loc,axis=1)-.05*np.linalg.norm(loc-p.xy,axis=1)
    return loc[np.argsort(-score-np.where(gap>90,0,-500))[:14]]

def options(p,sites,z):
    if p.up:
        # Prefer grasping across the two hands/earmuffs; keep pads above the seat.
        for a in ([0,90] if p.f=='scarf' else [0] if p.f=='earmuffs' else [0,30,-30,60,-60,90]):
            for k in [1,-1]:
                phi=p.yaw+np.pi*.5+a*DEG
                for tilt in ([0,12,-12,21,-21] if p.c[1]<-130 or abs(p.c[0])>500 or not z else [0]):
                    for xy in sites[:1 if z else 5]:
                        yield phi,tilt,phi,-tilt,k,xy,abs(tilt)*.18+(a==90 and p.f=='scarf')
    else:
        # Rotating about the jaw line splits the turn between two accessible poses.
        for phi in ([p.phi] if p.theta<155 else np.arange(0,360,45)*DEG):
            for angle in [0,15,27,38,47,54,-12]:
                if angle>p.theta-12:continue
                out=np.clip(p.theta-angle-3,10,61)
                for i,xy in enumerate(sites):
                    beta=np.arctan2(-xy[1],xy[0]);
                    az=(np.array([30,-30,155,205,85,-90]) if i<4 else np.array([30,-30,155,205]))*DEG
                    for b in az:
                        if (xy@np.array([np.cos(b),np.sin(b)])) < -112 and out>45:continue
                        for k in [-1,1]:
                            yield phi,angle,b,out,k,xy,.14*i+.025*abs(angle-23)+.03*max(0,out-50)+.4*max(0,p.theta-angle-out-9)

def endpoints(p,sites,z):
    opt=list(options(p,sites,z));N=len(opt)
    a,b,u,v,k,xy,cost=[np.array(t) for t in zip(*opt)]
    common=np.where(k[:,None,None]>0,frame(Y,-Z),frame(-Y,-Z))
    R=rz(a)@ry(b*DEG)@common;T=rz(u)@ry(-v*DEG)@common
    axis=R[:,:,0]@p.r
    hi=support('rest_'+p.f,axis);lo=support('rest_'+p.f,-axis)
    w=hi+lo;offset=(hi-lo)*.5
    if p.up and p.f in ('hat','pompom'):
        cost+=np.maximum(0,(abs(axis[:,1])-.35)*12)
    depth={'base':14,'scarf':12,'earmuffs':10,'hat':13,'pompom':13}[p.f] if p.up else 14
    d=np.minimum(depth,(p.c[2]-2.2-13.5*abs(R[:,2,1]))/(-R[:,2,2]))
    delta=(d-edge(w))
    h=HEIGHT[p.f]+z+(3.2 if z else 5.5)
    goal=np.c_[xy,np.maximum(h,3.8+13.5*abs(T[:,2,1])-d*T[:,2,2])]
    A=tool(p.c+offset[:,None]*R[:,:,0],R,delta)
    B=tool(goal+offset[:,None]*T[:,:,0],T,delta)
    # Deduplicate IK queries at common grasp and placement poses.
    def solve(P,r):
        x,j,inv=np.unique(np.column_stack((P,r.reshape(len(P),9))).round(4),axis=0,return_index=True,return_inverse=True)
        q=ik(P[j],r[j]);return q[inv]
    l=solve(A,R);r=solve(B,T)
    valid=np.flatnonzero(np.isfinite(l+r).all(1)&(d>5)&(w<115))
    def dist(x):return np.max(abs(x),axis=1)
    cost+=1.3*(dist(l-Q0)+dist(r-Q0))+1.9*dist(l-r)
    for i in valid[np.argsort(cost[valid])]:
        yield cost[i],A[i],B[i],R[i],T[i],w[i],goal[i]

def clear(q,wx,parts,built):
    if not parts and not built:return True
    # Swept pad, finger and payload envelope vs. protected stacks and loose parts.
    path=(q[:-1,None]+np.diff(q,axis=0)[:,None]*np.linspace(0,1,13)[None,:,None]).reshape(-1,6)
    t,r=poses(path);ctr=t+r[:,:,0]*1.742
    u=r[:,:,0]*(wx*.5+6);v=r[:,:,2];
    pts=np.stack([ctr,ctr+u,ctr-u,ctr+u-v*46,ctr-u-v*46,ctr+u-v*93,ctr-u-v*93],axis=1).reshape(-1,3)
    radius=np.tile([36,19,19,23,23,25,25],len(t))
    for c,h,d in [(a.xy,70,RAD[a.f]+3) for a in parts]+[(a,156,46) for a in built]:
        if np.any((pts[:,2]<h+radius)&(((pts[:,:2]-c)**2).sum(1)<(radius+d)**2)):return False
    return True

class Planner:
    def __init__(self):self.guard=Guard()
    def plan(self,p,parts,built,base=None):
        z=0 if base is None else 44 if p.f=='scarf' else 86
        sites=staging(p,parts,built) if not z else [base.xy]
        avoid=[a for a in parts if a is not p and a is not base]
        candidates=endpoints(p,sites,z)
        from itertools import islice
        steps=0
        while steps<96:
            cand=list(islice(candidates,16));steps+=len(cand)
            if not cand:return
            height=211 if built else 162
            paths=[];rs=[]
            for _,a,b,r,t,w,_ in cand:
                paths.append([a+(height-a[2])*Z,a+42*Z,a,b,b+35*Z,b+(max(height,b[2]+85)-b[2])*Z])
                rs.append([r]*3+[t]*3)
            qs=ik(np.vstack(paths),np.vstack(rs)).reshape(-1,6,6)
            for (cost,a,b,r,t,w,goal),q in zip(cand,qs):
                if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:continue
                # Approach, lift, carry, lower, retreat. All segments start and end at rest.
                path=np.vstack([Q0,q[:3],q[1::-1],q[:2:-1],q[4:],Q0])
                width=float(w)+19
                if not clear(path,width,avoid,built):continue
                vs=[target(u,width*.001) for u in path]
                if any(self.guard.path(vs[i],vs[j]) for i,j in [(0,1),(1,2),(2,3),(5,6),(6,7),(7,8),(10,11)]):continue
                if self.guard.path(target(q[2],.001*(w-5)),vs[3]) or self.guard.path(target(q[3],.001*(w-5)),vs[8]):continue
                return Move(p,goal,t@r.T@p.r,float(w),path,cost,bool(z))
