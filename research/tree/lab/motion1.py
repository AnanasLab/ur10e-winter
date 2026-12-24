"""Cartesian targets, IK and swept motion in the measured table frame."""
import numpy as np
from scipy.spatial.transform import Rotation
from sorbonne.model import fk, LINKS, Q0, table_pose
from sorbonne.envelope import LOW, HIGH
from sorbonne_control.control import Guard, target

TABLE = table_pose()
INV = np.linalg.inv(TABLE)
Z = np.array([0.,0.,1.])
AXES = np.array([l[5] for l in LINKS[1:7]])


def tool(push, pitch=0., flip=1):
    p = np.array([*push,0.])
    z = p*np.sin(pitch) - Z*np.cos(pitch)
    x = flip*np.cross(Z, p)
    return np.column_stack((x, np.cross(z,x),z))


def ik(points, rot, start=Q0):
    """Batched geometric Jacobian. No clipping of unreachable solutions."""
    points = np.atleast_2d(points)
    pos = points@TABLE[:3,:3].T + TABLE[:3,3]
    R = TABLE[:3,:3] @ rot
    q = np.broadcast_to(start,(len(points),6)).copy()
    for _ in range(22):
        links = fk(q,0)
        t = links['tcp']
        err = np.column_stack((pos-t[:,:3,3],Rotation.from_matrix(R@t[:,:3,:3].transpose(0,2,1)).as_rotvec()))
        if abs(err).max()<2e-6:break
        a = np.stack([links[k[0]] for k in LINKS[1:7]],1)
        w = (a[:,:,:3,:3]@AXES[:,:,None])[...,0]
        v = np.cross(w,t[:,None,:3,3]-a[:,:,:3,3])
        jt = np.concatenate((v,w),2)
        step = np.linalg.solve(jt.transpose(0,2,1)@jt+.0002*np.eye(6),err[:,:,None])
        dq = (jt@step)[...,0]
        q += dq/np.maximum(1,abs(dq).max(1,keepdims=True)/.6)
    q[:,5] %= 2*np.pi
    ok = (abs(err).max(1)<.00015) & (q>=LOW).all(1)&(q<=HIGH).all(1)
    return q,ok

WIDTH = .046


def times(q, speed=.32):
    # The controller interpolates every pair with a rest-to-rest cubic.
    a = np.linspace(0,1,11)[None,:,None]
    path = (q[:-1,None,:]*(1-a)+q[1:,None,:]*a).reshape(-1,6)
    t = fk(path,0)['tcp'][:,:3,3].reshape(-1,11,3)
    dist = np.linalg.norm(np.diff(t,axis=1),axis=2).max(1)*10
    span = abs(np.diff(q,axis=0)).max(1)
    dt = np.maximum.reduce((2.1*span,np.sqrt(2.15*span),1.51*dist/speed,np.full_like(dist,.1)))
    return np.cumsum(np.ceil(dt/.008))*.008


def perch(side):
    p = [.302*side-.008, .182, .655]
    q, ok = ik(p, tool([0,1]))
    assert ok[0]
    return q[0]


def stroke(start, end, pitch, tilt, flip=1):
    size = np.linalg.norm(end-start)
    d = (end-start)/size
    n = max(3, int(np.ceil(size/.063)), int(np.ceil(abs(pitch-tilt)/.155)))
    alpha = np.linspace(0,1,n+1)
    angle = tilt+(pitch-tilt)*alpha
    # Table clearance is measured at the lowest corner of the rubber pad.
    low = .007 + .016*np.cos(angle) + .014*abs(np.sin(angle))
    touch = np.column_stack((start+alpha[:,None]*(end-start),low))
    r = np.stack([tool(d,b,flip) for b in angle])
    top = touch[0]+[0,0,.135]
    leave = touch[-1]-np.r_[d*.069,0.]
    pts = np.vstack((top,touch,leave,leave+[0,0,.135]))
    rots = np.concatenate((r[:1],r,r[-1:],r[-1:]))
    return pts,rots


# Conservative tiers for the boughs, decreasing radius with height. Approximate
# each gripper section by a rectangular cross section normal to the tool axis.
def clear(q, tree, flip=1):
    path = np.linspace(q[:-1],q[1:],19).reshape(-1,6)
    arm = fk(path,0)
    t = INV @ arm['tcp']
    p = t[:,:3,3] - np.r_[tree,0.]
    z = t[:,:3,2]
    y = t[:,:3,1]
    x = t[:,:3,0]
    def gap(v, radius):
        h = v[:,2]
        a = np.interp(h-radius,[.0,.084,.114,.137,.166,.212,.314,.455,.54,.63,.66],
                       [.076,.076,.155,.237,.237,.216,.19,.143,.065,.022,0])
        return np.hypot(*v[:,:2].T) - a - radius
    # Gripper, camera housing, wrist joints, and the length of the forearm.
    v = p-.135*z
    errs = [gap(p-.127*z,.043), gap(p-.198*z,.051), gap(p-.23*z-.095*y,.044)]
    for side in (-1,1):
        errs.extend((gap(p-.075*z+side*.057*x,.021),gap(v+side*.055*x,.018),
                     gap(p-.222*z-.10*y+side*.045*x,.023)))
    elbow, w1, w2, w3 = [(INV@arm[k+'_link'])[:,:3,3]-np.r_[tree,0.] for k in ('forearm','wrist_1','wrist_2','wrist_3')]
    for a,b,n,r in ((elbow,w1,7,.074),(w1,w2,3,.066),(w2,w3,3,.055)):
        errs.extend(gap(a+(b-a)*s,r) for s in np.linspace(0,1,n))
    return np.min(errs)


class Routes:
    def __init__(self):
        self.guard = Guard(stand_margin=.001)
        self.look = {i:perch(i) for i in (-1,1)}

    def fail(self,q):
        prev = target(q[0],WIDTH)
        for p in q[1:]:
            end = target(p,WIDTH)
            why = self.guard.path(prev,end)
            if why:return why
            prev = end

    def choices(self, a, b, side, tree):
        candidates = [(pitch,tilt) for pitch in (.54,.37) for tilt in (.04,-.30,-.56)]
        strokes = [stroke(a,b,*opt) for opt in candidates]
        lens = [len(t) for t,_ in strokes]
        q, ok = ik(np.vstack([t for t,_ in strokes]),np.vstack([r for _,r in strokes]))
        for opt, l in zip(candidates,lens):
            seg, valid = q[:l], ok[:l]
            q,ok = q[l:],ok[l:]
            if not valid.all() or abs(np.diff(seg,axis=0)).max()>1.:yield opt,'ik',None;continue
            path = np.vstack((self.look[side],seg,self.look[side]))
            why = self.fail(path)
            if why:yield opt,why,None;continue
            g = clear(path,tree)
            yield opt, (f'fir {g:.3f}' if g<.006 else ''), path

    def close(self):
        self.guard.close()
