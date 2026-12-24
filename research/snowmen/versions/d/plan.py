"""Plan one contact, transfer and release. Angular offsets given in degrees."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
import numpy as np
from arm import Q0,X,Y,Z,DEG,ry,rz,frame,tool,edge,ik,poses,target,Guard,times,fk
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

def closed(p,w):
    # The nose or rim can stick out beyond the narrow pad. Approach open to
    # the whole silhouette, close to the round core (actual travel stops at contact).
    return 39. if not p.up and p.f in KEYS[2:] else w-6.5

def staging(p,parts,built):
    # Free space for a roll and a second observation; prefer central, well-seen sites.
    loc=np.array([[x,y] for y in [-98,-12,92,155] for x in range(-400,421,85)])
    gaps=[np.linalg.norm(loc-p.xy,axis=1)-40]
    for x in parts:
        if x is not p:gaps.append(np.linalg.norm(loc-x.xy,axis=1)-RAD[x.f])
    for x in built:gaps.append(np.linalg.norm(loc-x,axis=1)-105)
    gap=np.min(gaps,axis=0);score=np.minimum(145,gap)-.14*np.linalg.norm(loc,axis=1)-.04*np.linalg.norm(loc-p.xy,axis=1)
    order=np.argsort(-score)
    return loc[order[gap[order]>76][:12]]

def options(p,sites,z,relocate):
    if relocate:
        # A grasp accessible near the guard may not permit a full turn. Move inland.
        for a in range(0,180,15):
            for b in [0,-15,15,-26,26,-37,37]:
                for i,xy in enumerate(sites[:4]):
                    for k in [-1,1]:
                        yield a*DEG,b,a*DEG,0,k,xy,i*.3+abs(b)*.035
        return
    if p.up:
        # Prefer grasping across the two hands/earmuffs; keep pads above the seat.
        for a in ([0,90] if p.f=='scarf' else [0] if p.f=='earmuffs' else [0,30,-30,60,-60,90]):
            for k in [1,-1]:
                phi=p.yaw+np.pi*.5+a*DEG
                for tilt in ([0,12,-12,21,-21] if min(x[1] for x in sites)<-120 or p.c[1]<-120 or abs(p.c[0])>500 or not z else [0]):
                    for xy in sites[:1 if z else 5]:
                        yield phi,tilt,phi,-tilt,k,xy,abs(tilt)*.18+(a==90 and p.f=='scarf')
    else:
        # Rotating about the jaw line splits the turn between two accessible poses.
        for phi in ([p.phi] if p.theta<155 else np.arange(0,360,45)*DEG):
            for angle in [0,16,27,36,45,52,60,-12]:
                if angle>p.theta-12:continue
                out=np.clip(p.theta-angle-3,10,61)
                for i,xy in enumerate(sites):
                    az=np.array([30,-30,195,210,345,165,60,-90] if i<5 else [30,-30,195,210,345])*DEG
                    for b in az:
                        if out>45 and np.cos(b)*xy[0]+np.sin(b)*xy[1] < -112:continue
                        for k in [-1,1]:
                            yield phi,angle,b,out,k,xy,.14*i+.025*abs(angle-23)+.03*max(0,out-50)+.4*max(0,p.theta-angle-out-9)

def endpoints(p,sites,z,relocate=False):
    opt=list(options(p,sites,z,relocate))
    if not opt:return
    a,b,u,v,k,xy,cost=[np.array(t) for t in zip(*opt)]
    common=np.where(k[:,None,None]>0,frame(Y,-Z),frame(-Y,-Z))
    R=rz(a)@ry(b*DEG)@common;T=rz(u)@ry(-v*DEG)@common
    if p.retry and not p.up and not relocate:
        # Same extra roll at both contacts preserves the planned object rotation.
        spin=rz(k*16*DEG)
        R=R@spin;T=T@spin
    axis=R[:,:,0]@p.r
    hi=support('rest_'+p.f,axis);lo=support('rest_'+p.f,-axis)
    w=hi+lo;offset=(hi-lo)*.5
    if p.up and p.f in ('hat','pompom'):
        cost+=np.maximum(0,(abs(axis[:,1])-.35)*12)
    depth={'base':14,'scarf':12,'earmuffs':10,'hat':13,'pompom':13}[p.f] if p.up else 14
    if not p.up and p.f in KEYS[2:]:
        offset[:]=0
        if p.f!='pompom' and (p.f=='hat' or p.theta>110):depth=10
    low=13.5*abs(R[:,2,1])+(w/2+9.5)*abs(R[:,2,0])
    d=np.minimum(depth,(p.c[2]-2.2-low)/(-R[:,2,2]))
    delta=d-edge(np.minimum(w,46) if not p.up and p.f in KEYS[2:] else w)
    h=HEIGHT[p.f]+z+(3.2 if z else 5.5)
    if not z:
        normal=(T[:,2:3,:]@R.transpose(0,2,1)@p.r)[:,0]
        h=np.maximum(h,support("rest_"+p.f,-normal)+3.5)
        # Small support polygons: near-vertical releases are much less
        # likely to roll back into the previous pose, especially for hats.
        residual=np.arccos(normal[:,2].clip(-1,1))/DEG
        cost+=(.05 if relocate else .19 if p.f in KEYS[2:] else .08)*np.maximum(0,residual-9)
    goal=np.c_[xy,np.maximum(h,3.8+13.5*abs(T[:,2,1])+(w/2+9.5)*abs(T[:,2,0])-d*T[:,2,2])]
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
    t,r,joints=fk(path,sweep=True);ctr=t+r[:,:,0]*1.742
    u=r[:,:,0];v=r[:,:,2]; y=r[:,:,1]
    pad=u*(wx*.5+5); outer=u*(wx*.5+23)
    pts=[ctr,ctr+pad,ctr-pad,ctr+pad-45*v,ctr-pad-45*v,ctr+outer-77*v,ctr-outer-77*v,
         ctr+outer-111*v,ctr-outer-111*v,ctr-145*v,ctr-188*v,ctr-231*v,ctr-268*v,ctr-315*v,
         ctr-212*v-95*y,ctr-226*v-93*y-40*u,ctr-226*v-93*y+40*u]
    # Flange does not locate the first two wrist housings: these can get
    # closer to a neighbouring tower than even the gripper at large tilts.
    radii=[37,17,17,19,19,22,22,26,26,60,55,52,55,55,35,34,34]
    for i,steps in enumerate([8,2,2]):
        for frac in np.arange(1,steps+1)/steps:
            pts.append(joints[:,i]*(1-frac)+joints[:,i+1]*frac)
            radii.append(72 if i==0 else 66)
    radius=np.tile(radii,len(t))
    pts=np.stack(pts,1).reshape(-1,3)
    for c,h,d in [(a.xy,69,RAD[a.f]+3) for a in parts]+[(a,151,43) for a in built]:
        low=pts[pts[:,2]<h+radius,:2]-c
        if len(low) and np.any((low*low).sum(1)<(radius[pts[:,2]<h+radius]+d)**2):return False
    return True

class Planner:
    def __init__(self):self.guard=Guard()

    def plan(self,p,parts,built,base=None,relocate=False):
        z=0 if base is None else 44 if p.f=='scarf' else 86
        sites=staging(p,parts,built) if not z else [base.xy]
        if not len(sites):return
        avoid=[a for a in parts if a is not p and a is not base]
        candidates=endpoints(p,sites,z,relocate)
        height=216 if built else 162

        @lru_cache(None)
        def approach(end,R,w,dz):
            end=np.array(end);R=np.array(R).reshape(3,3)
            q=ik([end+Z*(max(height,end[2]+85)-end[2]),end+Z*dz,end],R)
            if not np.isfinite(q).all() or abs(np.diff(q[:,5])).max()>3.5:return
            if not clear(q,w+19,avoid,built):return
            vs=[target(u,.001*(w+19)) for u in [Q0,*q]]
            if any(self.guard.path(a,b) for a,b in zip(vs,vs[1:])):return
            if self.guard.path(target(q[2],.001*closed(p,w)),vs[3]):return
            return q

        for cost,a,b,r,t,w,goal in islice(candidates,1300):
            left=approach(tuple(a),tuple(r.ravel()),w,42)
            if left is None:continue
            right=approach(tuple(b),tuple(t.ravel()),w,35)
            if right is None or abs(left[0,5]-right[0,5])>3.5:continue
            if self.guard.path(target(left[0],w*.001),target(right[0],w*.001)):continue
            path=np.vstack([Q0,left,left[1::-1],right,right[1::-1],Q0])
            if clear(path,w+19,avoid,built):return Move(p,goal,t@r.T@p.r,float(w),path,cost,bool(z))
