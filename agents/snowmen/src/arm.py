"""Calibrated UR10e motion in the table frame (millimetres, radians)."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from sorbonne.model import LINKS, Q0, table_pose
from sorbonne_control.control import MAX, MIN

DEG = np.pi / 180
X, Y, Z = np.eye(3)
TABLE = table_pose()


def rz(a):
    return Rot.from_rotvec(np.asarray(a)[..., None] * Z).as_matrix()


def ry(a):
    return Rot.from_rotvec(np.asarray(a)[..., None] * Y).as_matrix()


def frame(x, z):
    return np.stack((x, np.cross(z, x), z), axis=-1)


def tool(c, R, d):
    # d: distance to the pad's leading edge, measured along approach
    return c - R[..., 0] * 1.742 + R[..., 2] * np.asarray(d)[..., None]


def edge(w):
    """Offset of the leading pad edge from TCP as the linkage moves, in mm."""
    return 18.81 - 0.01378 * w - 0.000946 * w * w - 0.00000293 * w**3


# Batched differential IK in calibrated base coordinates.
axes = np.array([n[-1] for n in LINKS[1:7]])
end = LINKS[7][2] @ LINKS[8][2]


def fk(q, sweep=False):
    q = np.atleast_2d(q)
    rots = Rot.from_rotvec((q[:, :, None] * axes).reshape(-1, 3)).as_matrix().reshape(len(q), 6, 3, 3)
    t = np.broadcast_to(LINKS[0][2], (len(q), 4, 4))
    pts = []
    dirs = []
    for i, link in enumerate(LINKS[1:7]):
        t = t @ link[2]
        pts.append(t[:, :3, 3])
        dirs.append(t[:, :3, :3] @ axes[i])
        t[:, :3, :3] = t[:, :3, :3] @ rots[:, i]
    t = t @ end
    a = np.stack(dirs, 1)
    if sweep:
        transform = np.linalg.inv(TABLE)
        joints = (np.stack(pts[2:], 1) - TABLE[:3, 3]) @ TABLE[:3, :3] * 1000
        tcp = transform @ t
        return tcp[:, :3, 3] * 1000, tcp[:, :3, :3], joints
    return t, np.concatenate((np.cross(a, t[:, None, :3, 3] - np.stack(pts, 1)), a), axis=2).transpose(
        0, 2, 1
    )


def ik(p, r, seed=None):
    p = np.atleast_2d(p) @ TABLE[:3, :3].T * 0.001 + TABLE[:3, 3]
    r = TABLE[:3, :3] @ np.asarray(r)
    if seed is None:
        q = np.tile(Q0, (len(p), 1))
        q[:, 0] += np.arctan2(p[:, 0] - 0.135, -p[:, 1])
        q[:, 1] += 0.55
        q[:, 3] -= 0.32
    else:
        q = np.broadcast_to(seed, (len(p), 6)).copy()
    for i in range(18):
        t, j = fk(q)
        dp = p - t[:, :3, 3]
        dr = Rot.from_matrix(r @ t[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        e = np.c_[dp, dr]
        err = np.max(abs(e), axis=1)
        if err.max() < 2e-7:
            break
        v = j.transpose(0, 2, 1) @ np.linalg.solve(
            j @ j.transpose(0, 2, 1)
            + np.eye(6) * np.minimum(0.001, err**2)[:, None, None]
            + np.eye(6) * 1e-10,
            e[:, :, None],
        )
        v = v[:, :, 0]
        q += v / np.maximum(np.max(abs(v), axis=1, keepdims=True) / 0.63, 1)
    q[:, 5] = (q[:, 5] - Q0[5] + np.pi) % (2 * np.pi) - np.pi + Q0[5]
    q[(err > 1e-5) | np.any((q < MIN[:6] + 0.003) | (q > MAX[:6] - 0.003), axis=1)] = np.nan
    return q


def times(q, slow=False):
    """Stop at every knot; bound joint rate, acceleration and TCP speed for the cubic."""
    dq = np.diff(q, axis=0)
    d = abs(dq).max(axis=1)
    interp = q[:-1, None, :] + dq[:, None, :] * np.linspace(0, 1, 7)[None, :, None]
    jac = fk(interp.reshape(-1, 6))[1][:, :3].reshape(-1, 7, 3, 6)
    dist = np.linalg.norm((jac @ dq[:, None, :, None])[..., 0], axis=2).max(1)
    # Maxima for a cubic over T: 1.5 * delta / T; 6 * delta / T².
    rate, accel, tcp = (0.172, 1.76, 0.075) if slow else (1.5 / 2.08, 2.5, 1.5 / 4.15)
    dt = np.maximum.reduce(
        (1.5 * d / rate, np.sqrt(6 * d / accel), 1.5 * dist / tcp, np.full(len(d), 0.12))
    )
    return np.cumsum(np.ceil(dt / 0.008)) * 0.008
