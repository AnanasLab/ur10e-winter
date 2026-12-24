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


def station(p,others):
    rad=p[2]; y=min(.205,.251-rad)
    pts=[np.array([x,y,rad]) for x in np.linspace(.225,.494,12)]
    def quality(q):
        space=min(clearance(q,others,direction(AZ)),.133)
        return space-.31*abs(q[0]-.362)
    return max(pts,key=quality)


def grab(q0,p,a,span,transfer=False):
    # First pick and drop with identical tool attitude: keep the natural
    # two-point rest. Near the rail tip the wrist inwards for clearance.
    rad=p[2];w=2*rad;v=min(.14,w+max(.029,2*span+.018));g=offset(w)+Z*.017
    b0=180-np.rad2deg(slant(rad))
    angles=b0+np.array([0,12,23]) if transfer else [73,77,69,81]
    for b in angles:
        f=-1 if transfer else 1
        alpha=np.deg2rad(b0-b);d=direction(a)
        R=grasp(f*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d)
        q=ik(p-R@g+np.array([.155,.052,.018,0])[:,None]*Z,R)
        if not valid(q).all() or abs(q[0,5]-q[-1,5])>.9 or blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(q0,v,q[0],v):continue
        if not transfer and blocked(q[0],w,INSPECT,w):continue
        return q,v,g,b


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


def contact(q0,cups,top,w,eye):
    # Two families of approach. On the far side the raised via points
    # avoid sweeping the ball through the boughs and the upper tier.
    started=time.monotonic()
    v=w+.025
    for far in [False,True]:
        bridge=[EAST,NORTH] if far else []
        start=NORTH if far else q0
        back=NORTH if far else rest
        candidates=[]
        for cup,c in cups:
            phi=np.rad2deg(np.arctan2(*(cup-top)[1::-1]))
            if far!=(phi>73):continue
            for yaw in range(94,117,4) if far else range(6,39,4):
                delta=abs(phi-yaw)
                if delta>61:continue
                for b in ([69,73,65,77,61] if far else [69,65,61,73,57,53]):
                    cost=delta*.009+abs(b-69)*.045-min(c,2)*.20-1.42*cup[2]+abs(yaw-(102 if far else 18))*.025
                    candidates.append([cost,*cup,yaw,b])
        if not candidates:continue
        cost,x,y,z,yaw,b=np.array(candidates).T
        beta=np.deg2rad(b)[:,None];u=direction(np.deg2rad(yaw))
        R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
        pts=np.stack([x,y,z],1);end=pts-R@eye-Z*.00075
        Q=ik(np.vstack([end,end+u*.125]),np.vstack([R,R])).reshape(2,-1,6)
        good=valid(Q).all(0)
        cost+=np.max(abs(Q[1]-start),axis=1)*.34
        if far:
            yield q0,0
            if not safe([q0,*bridge],[w]*3) or not safe([*bridge[::-1],rest],[v]*3):continue
        for i in np.argsort(cost):
            if not good[i]:continue
            if time.monotonic()-started>.055:
                yield q0,0
                started=time.monotonic()
            q,h=Q[:,i]
            if blocked(q,w,q,v) or blocked(h,v,q,v):continue
            if blocked(start,w,h,w) or blocked(h,v,back,v):continue
            path=dock(start,pts[i],u[i],R[i],eye,w)
            if path is not None:return pts[i],bridge,path


def dock(q0,cup,d,R,eye,w):
    dest=cup-.00075*Z-R@eye
    pos=dest+np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]*d+np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]*Z
    q=ik(pos,R);v=w+.025
    path=[*q[:6],*q[5:]]
    if safe([q0,*path],[w]*7+[v]*5):return path
