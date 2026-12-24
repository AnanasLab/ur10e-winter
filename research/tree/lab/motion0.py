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


def stroke(start, end, flip=1, pitch=.37, tilt=0):
    delta = end - start
    size = np.linalg.norm(delta)
    d = delta/size
    n = max(3,int(np.ceil(size/.07)))
    # Standoff and exit; the pitch moves the bulky wrist outside the boughs.
    a = np.linspace(0,1,n+1)
    angle = tilt + (pitch-tilt)*np.clip((a-.25)/.75,0,1)
    touch = np.column_stack((start+a[:,None]*delta, .005+.016*np.cos(angle)+.0135*abs(np.sin(angle))))
    r = np.array([tool(d,b,flip) for b in angle])
    top = touch[0]+[0,0,.137]
    leave = touch[-1]-np.r_[d*.084,0.]
    pts = np.vstack((top,touch,leave,leave+[0,0,.126]))
    rots = np.concatenate((r[:1],r,r[-1:],r[-1:]))
    q,ok = ik(pts,rots)
    return q,ok


def perch(side):
    p = [.302*side-.008, .182, .655]
    q, ok = ik(p, tool([0,1]))
    assert ok[0]
    return q[0]
