"""Use a free patch to regrasp if a direct tilted pick is not possible."""
from motion import *
import time

INSPECT=np.array([1.96,-1.35,2.21,.34,2.78,1.19])
from magnets import direction,slant

AZ=np.arctan2(TABLE[2,1],TABLE[2,0])


def clearance(p,others,d=None):
    if not len(others):return .25
    diff=np.array(others)-p
    if d is not None:diff-=np.clip(diff@d,0,.076)[:,None]*d
    return np.min(np.linalg.norm(diff[:,:2],axis=1)-np.array(others)[:,2]-p[2])


def station(p,others):
    rad=p[2]; y=min(.225,.259-rad)
    pts=[np.array([x,y,rad]) for x in np.linspace(.285,.475,8)]
    quality=lambda q:min(clearance(q,others,direction(AZ)),.145)-.25*abs(q[0]-.342)
    return max(pts,key=quality)


def grab(q0,p,a,span,vertical=False):
    rad=p[2];w=2*rad;v=min(.14,w+max(.021,2*span+.012));g=offset(w)+Z*.017
    b=np.array([180-np.rad2deg(slant(rad))] if vertical else [73,77,69,81,65,85,90,95,101])
    f=-1 if vertical else 1
    alpha=np.pi-np.deg2rad(b)[:,None]-slant(rad);d=direction(a)
    x=np.broadcast_to(f*np.cross(Z,d),(len(b),3))
    R=grasp(x,-np.cos(alpha)*Z-np.sin(alpha)*d)
    st=p-R@g
    pos=st[:,None]+np.array([.155,.052,.018,0])[:,None]*Z
    Q=ik(pos.reshape(-1,3),np.repeat(R,4,0)).reshape(-1,4,6)
    for i in np.flatnonzero(valid(Q).all(1)):
        q=Q[i]
        if abs(q[0,5]-q[-1,5])>.9 or blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(q0,v,q[0],v):continue
        if not vertical and blocked(q[0],w,INSPECT,w):continue
        return q,v,g,b[i]


def cap(w,b,g):
    beta=np.deg2rad(b)
    return g+(w/2+.00788)*np.array([0,np.sin(beta),-np.cos(beta)])


def contact(q0,cups,top,w,eye):
    budget=time.monotonic()
    # The pivot admits tilt: place the pole face, not the ball centre.
    candidates=[]
    for cup,c in cups:
        phi=np.arctan2(*(cup-top)[1::-1]);
        if np.cos(phi)<.27:continue
        for yaw in range(6,42,4):
            da=abs(np.rad2deg(phi)-yaw)
            if da>54:continue
            for b in [69,65,61,73,57,53]:
                cost=da*.008+abs(b-68)*.045-min(c,2)*.20-1.42*cup[2]+abs(yaw-18)*.025
                candidates.append([cost,*cup,yaw,b])
    if not candidates:return
    cost,x,y,z,yaw,b=np.array(candidates).T
    beta=np.deg2rad(b)[:,None]; u=direction(np.deg2rad(yaw))
    R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    cups=np.stack([x,y,z],1);end=cups-R@eye-Z*.00095
    Q=ik(np.vstack([end,end+u*.125]),np.vstack([R,R])).reshape(2,-1,6)
    good=valid(Q).all(0)
    cost+=np.max(abs(Q[1]-q0),axis=1)*.34
    v=w+.025
    for i in np.argsort(cost):
        if not good[i]:continue
        if time.monotonic()-budget>.055:
            yield q0,0
            budget=time.monotonic()
        q,h=Q[:,i]
        if blocked(q,w,q,v) or blocked(h,v,q,v):continue
        if blocked(q0,w,h,w):continue
        if blocked(h,v,rest,v):continue
        path=dock(q0,cups[i],u[i],R[i],eye,w)
        if path is not None:return cups[i],path


def dock(q0,cup,d,R,eye,w):
    dest=cup-.00095*Z-R@eye
    pos=dest+np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]*d+np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]*Z
    q=ik(pos,R);v=w+.025
    path=[*q[:6],*q[5:]]
    if safe([q0,*path],[w]*7+[v]*5):return path
