"""Reorient a sphere on free table space, then transfer to the lateral seat."""
from motion import *
from magnets import direction,slant


def clearance(p,others,d=None):
    if not len(others):return .25
    diff=np.array(others)-p
    if d is not None:
        diff-=np.clip(diff@d,0,.081)[:,None]*d
    return np.min(np.linalg.norm(diff[:,:2],axis=1)-np.array(others)[:,2]-p[2])


def station(p,others):
    pts=[]
    for x,y,a in [(.20,-.125,158),(.34,-.108,168),(.123,-.115,152),(.24,.013,160),(.41,.005,172),(.47,.11,178),(.315,.12,168),(.14,.060,151),(.24,-.202,158),(.42,-.19,173)]:
        c=np.array([x,y,p[2]])
        s=clearance(c,others,direction(np.deg2rad(a)))
        if s>.036:pts.append((min(s,.09)-.1*np.linalg.norm(c-p),c,np.deg2rad(a)))
    if pts:return max(pts,key=lambda x:x[0])[1:]


def reorient(q0,p,angle,place,az):
    w=2*p[2];v=w+.023;g=offset(w)+Z*.021
    yaw=np.arange(12)*np.pi/6
    x=direction(np.stack([yaw,yaw-angle+az],1)); rot=grasp(x,np.broadcast_to(-Z,x.shape))
    pp=np.array([p,place+.00035*Z])-rot@g
    pos=pp[:,:,None]+np.array([.149,.045,.0])[:,None]*Z
    q=ik(pos.reshape(-1,3),np.repeat(rot.reshape(-1,3,3),3,axis=0)).reshape(-1,2,3,6)
    cost=np.max(abs(q[:,0,0]-q0),axis=-1)+np.max(abs(q[:,0,0]-q[:,1,0]),axis=-1)+.25*np.abs(q[:,:,:,5]-np.pi).max((1,2))
    for j in np.argsort(cost):
        a,b=q[j];path=np.vstack([q0,a,a[2],a[1::-1],b,b[2],b[1::-1]])
        widths=[v]*4+[w]*6+[v]*3
        if safe(path,widths):return list(zip(path[1:],widths[1:]))
