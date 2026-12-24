"""Use a free patch to regrasp if a direct tilted pick is not possible."""
import time
from motion import *
from magnets import direction,slant

INSPECT=np.array([1.96,-1.35,2.21,.34,2.78,1.19])
EAST=np.array([.77,-2.30,2.59,.06,1.18,5.15])
NORTH=np.array([-.29,-1.26,2.57,.15,.11,5.91])
AZ=np.arctan2(TABLE[2,1],TABLE[2,0])


def clearance(p,others,d=None):
    if not len(others):return .25
    diff=np.array(others)-p
    if d is not None:diff-=np.clip(diff@d,0,.076)[:,None]*d
    return np.min(np.linalg.norm(diff[:,:2],axis=1)-np.array(others)[:,2]-p[2])


def stations(p,others,plan):
    rad=p[2]
    axis=fk(plan[0][-1])[0][0,:,0]
    y=min(.205,.251-rad,.235-(rad+.024)*abs(axis[1]))
    pts=[np.array([x,y,rad]) for x in np.linspace(.24,.54,17)]
    def quality(q):
        space=min(clearance(q,others,direction(AZ)),.133)
        return space-.34*abs(q[0]-.39)
    # Reserve room for the open pads during the second approach too.
    v=min(.14,rad*2+.047)
    for q in sorted(pts,key=quality,reverse=True):
        if clearance(q,others,direction(AZ))<.035:continue
        if finger_space(q,others,direction(AZ),v,.078):yield q


def finger_space(p,others,d,v,reach):
    # Top view of both fingers from pre-open to closed. A neighbour
    # between the tips is not necessarily in a pad's swept rectangle.
    if not len(others):return True
    dp=np.array(others)-p
    x=abs(dp@np.cross(Z,d)); y=dp@d
    dx=np.maximum(0,np.maximum(p[2]-.002-x,x-v/2-.016))
    dy=np.maximum(0,np.maximum(-.021-y,y-.021-reach))
    return np.all(np.hypot(dx,dy)>np.array(others)[:,2]+.006)


def grab(q0,p,a,span,transfer=False,others=()):
    # Carry upright without rotating the tool, then set the sphere down
    # in the area admitting a second, highly inclined grasp.
    rad=p[2];w=2*rad;v=min(.14,w+max(.029,2*span+.018));g=offset(w)+Z*.017
    b0=180-np.rad2deg(slant(rad))
    if transfer:
        opts=[(a+np.deg2rad(t),b0+k) for t in (0,30,-30,58,-58,86) for k in (0,12,24)]
    else:
        # Allow a small off-axis pinch, measured and compensated in hand.
        opts=[(a+da,b) for da in (0,-.135,.135) for b in (73,77,69,81)]
    axis,b=np.array(opts).T
    alpha=np.deg2rad(b0-b)[:,None];d=direction(axis)
    R=grasp((1 if not transfer else -1)*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d)
    pos=(p-R@g)[:,None]+np.array([.155,.052,.018,0])[:,None]*Z
    Q=ik(pos.reshape(-1,3),np.repeat(R,4,0)).reshape(-1,4,6)
    for i in np.flatnonzero(valid(Q).all(1)):
        q=Q[i]
        if abs(q[0,5]-q[-1,5])>.9:continue
        if not finger_space(p,others,d[i],v,.078 if not transfer else .032*abs(np.sin(alpha[i,0]))):continue
        if blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(q0,v,q[0],v):continue
        if not transfer and blocked(q[0],w,INSPECT,w):continue
        return q,v,g,b[i]


def drop(p,w,plan):
    # Test the route at the actual width on each leg.
    q,_,g,b=plan
    R=fk(q[-1])[0][0,:,:3]
    dest=ik(p+.00045*Z-R@g+np.array([.155,.052,.018,0])[:,None]*Z,R)
    v=w+.025
    if safe([q[0],*dest,*dest[::-1],rest],[w]*5+[v]*5):return dest


def cap(w,b,g):
    beta=np.deg2rad(b)
    return g+(w/2+.00788)*np.array([0,np.sin(beta),-np.cos(beta)])


def bearing(cup,top):
    x,y,_=cup-top
    return (np.rad2deg(np.arctan2(y,x))+30)%360-30


def candidates(cups,top,w,far):
    for cup,confidence in cups:
        phi=bearing(cup,top)
        if far!=(phi>73):continue
        # Place behind a neighbour before closing off its approach lane.
        outer=phi>155
        low=cup[2]<.18 and phi>50
        if outer and cup[2]<.35 and w>.075:continue
        if low: angles=[4,2,0,-2,-4]
        elif outer: angles=[100,98,96,94,92,90]
        else: angles=range(94,117,4) if far else range(6,39,4)
        for yaw in angles:
            for b in [69,65,73,61,77,57]:
                c=abs(b-69)*.045-min(confidence,2)*.20-1.42*cup[2]
                c+=abs(phi-yaw)*.009+abs(yaw-(102 if far else 18))*.025
                if confidence>0 and (outer or low): c-=2.2
                if confidence>0 and outer and cup[2]<.35: c-=1.
                yield c,*cup,yaw,b,24. if outer else 0.,float(low)


def contact(q0,cups,top,w,eye):
    # Batch IK before calling the more expensive continuous guard.
    v=w+.025
    far=bearing(cups[0][0],top)>73
    via=[EAST,NORTH] if far else []
    if far and (not safe([q0,*via],[w]*3) or not safe([*via[::-1],rest],[v]*3)):return
    yield q0,0
    rows=list(candidates(cups,top,w,far))
    if not rows:return
    cost,x,y,z,yaw,b,skew,low=np.array(rows).T
    beta=np.deg2rad(b)[:,None];u=direction(np.deg2rad(yaw))
    d=direction(np.deg2rad(yaw+skew))
    R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    # Large spheres have little magnetic capture range. Aim flush,
    # keeping a small standoff for the lighter, more mobile ones.
    gap=np.clip((.075-w)*.025,0,.00075)
    pts=np.stack([x,y,z],1);end=pts-R@eye-Z*gap
    Q=ik(np.vstack([end,end+d*.125]),np.vstack([R,R])).reshape(2,-1,6)
    good=valid(Q).all(0)&(np.max(abs(Q[0]-Q[1]),1)<2.2)
    cost+=np.max(abs(Q[1]-(NORTH if far else q0)),axis=1)*.34
    if far:
        # Prefer shorter wrist rotations on the last leg; avoid turning
        # the hand over in the vicinity of the lower branches.
        cost+=np.maximum(0,abs(Q[1,:,5]-NORTH[5])-1.3)*1.5
    started=time.monotonic()
    for i in np.argsort(cost):
        if not good[i]:continue
        if time.monotonic()-started>.048:
            yield q0,0
            started=time.monotonic()
        bridge=[rest] if low[i] else via
        start=bridge[-1] if bridge else q0
        back=bridge[-1] if bridge else rest
        q,h=Q[:,i]
        if blocked(q,w,q,v) or blocked(h,v,q,v):continue
        if blocked(start,w,h,w) or blocked(h,v,back,v):continue
        if low[i] and blocked(q0,w,rest,w):continue
        path=dock(start,end[i],u[i],d[i],R[i],w)
        if path is not None:return pts[i],bridge,path


def dock(q0,dest,u,d,R,w):
    # Clear the sphere axially before veering away from an occupied lane.
    dist=np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]
    shift=np.clip((dist-.045)/.080,0,1)*.125
    z=np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]
    q=ik(dest+dist*u+shift*(d-u)+z*Z,R);v=w+.025
    path=[*q[:6],*q[5:]]
    if safe([q0,*path],[w]*7+[v]*5):return path


def correct(path,delta,w,back):
    # The hand stays parallel through approach and release. Transition
    # to the new estimate while still clear of the branch.
    if not .0025<np.linalg.norm(delta)<.026:return
    T=fk(path[2:-1])[0]
    Q=ik(T[:,:,3]+T[:,:,:3]@delta,T[:,:,:3])
    v=w+.025
    updated=[*path[:2],*Q,path[-1],back]
    if safe(updated,[w]*6+[v]*6):path[2:-1]=Q
