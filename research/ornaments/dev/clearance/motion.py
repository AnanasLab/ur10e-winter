"""Calibrated UR kinematics and stand checks, independent of the episode."""
import numpy as np
from scipy.spatial.transform import Rotation
from sorbonne_control.control import Guard, HOME, LINKS, MIN, MAX, target
from sorbonne.model import table_pose

TABLE = table_pose()
INV = np.linalg.inv(TABLE)
Z = np.array([0.0, 0.0, 1.0])
# Use the larger geometric margins of the stand on both executors.
check = Guard(stand_margin=0.0055, self_margin=0.0075)
rest = HOME[:6]


def grasp(x, z):
    return np.stack((x, np.cross(z, x), z), axis=-1)


def offset(width):
    # Effective pad centre relative to TCP. The fingers travel on an arc.
    return np.stack((width * 0 + 0.001742, width * 0, -0.01384 - 1.3 * width**2 - 9 * width**4), -1)


def fk(q):
    q = np.atleast_2d(q)
    t = INV @ LINKS[0][2]
    axes = []
    origins = []
    for i, (_, _, m, _, _, axis) in enumerate(LINKS[1:7]):
        t = t @ m
        axes.append(np.broadcast_to(t[..., :3, :3] @ axis, (len(q), 3)))
        origins.append(np.broadcast_to(t[..., :3, 3], (len(q), 3)))
        v = np.broadcast_to(t, (len(q), 4, 4)).copy()
        v[:, :3, :3] = t[..., :3, :3] @ Rotation.from_rotvec(q[:, i:i + 1] * axis).as_matrix()
        t = v
    return (t @ LINKS[7][2] @ LINKS[8][2])[:, :3], np.stack(axes, 1), np.stack(origins, 1)


def ik(p, r):
    # Elbow up, wrist positive. Use nominal UR geometry as Newton initialiser.
    p = np.atleast_2d(p)
    r = np.broadcast_to(r, (len(p), 3, 3))
    x, y, z = r.transpose(2, 0, 1)
    e = p - 0.3555 * z - [-0.0005, 0.766, 0.342]
    h = np.linalg.norm(e[:, :2], axis=1)
    a = (np.arctan2(-e[:, 1], -e[:, 0]) - np.arcsin(0.174 / np.maximum(h, 0.175))) % (2 * np.pi)
    d = np.stack((-np.cos(a), -np.sin(a), a * 0), 1)
    v = np.cross(Z, d)
    dot = lambda x, y: (x * y).sum(1)
    b = np.arctan2(-z[:, 2], dot(z, d))
    s = dot(e, d) + 0.121 * np.sin(b)
    t = -e[:, 2] - 0.121 * np.cos(b)
    q3 = np.arccos(np.clip((s * s + t * t - 0.613**2 - 0.571**2) / (2 * 0.613 * 0.571), -0.995, 0.995))
    q2 = np.arctan2(t, s) - np.arctan2(0.571 * np.sin(q3), 0.613 + 0.571 * np.cos(q3))
    q = np.stack((a, q2, q3, b - q2 - q3, np.arccos(dot(z, v).clip(-1, 1)), np.arctan2(-dot(v, y), dot(v, x))), 1)
    for _ in range(3):
        f, w, u = fk(q)
        dp = p - f[:, :, 3]
        dw = Rotation.from_matrix(r @ f[:, :, :3].transpose(0, 2, 1)).as_rotvec()
        J = np.concatenate([np.cross(w, f[:, None, :, 3] - u), w], 2).transpose(0, 2, 1)
        q += np.linalg.solve(J + 1.e-10 * np.eye(6), np.c_[dp, dw][..., None])[:, :, 0].clip(-0.3, 0.3)
    q = rest + (q - rest + np.pi) % (2 * np.pi) - np.pi
    q[(np.linalg.norm(dp, axis=1) > 0.0007) | (np.linalg.norm(dw, axis=1) > 0.002)] = np.nan
    return q


def valid(q):
    return ((q > MIN[:6] + 0.002) & (q < MAX[:6] - 0.002)).all(axis=-1)


def blocked(q, w, r, b):
    return check.path(target(q, w), target(r, b))


def safe(q, width):
    if len(q) != len(width) or not valid(q).all():
        return False
    last = None
    for a, b in zip(q, width):
        now = target(a, b)
        if last is not None and check.path(last, now):
            return False
        last = now
    return True
