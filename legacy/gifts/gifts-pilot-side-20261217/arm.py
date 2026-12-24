"""Measured UR chain, calibrated jaw poses, guard against stand and self intersections."""

from dataclasses import dataclass
from functools import lru_cache
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from sorbonne.model import Q0, LINKS, fk, robot_shapes, shape_pose
from sorbonne_control.control import poses, target, Guard, pre
from geometry import T, rot, wrap

INV = np.linalg.inv(T)
J = np.array([x[-1] for x in LINKS[1:7]], dtype=float)
HOME = Q0.copy()
TRANS = np.stack([l[2] for l in LINKS[:9]])
TIP = TRANS[7] @ TRANS[8]
DOWN = np.diag([-1.0, 1.0, -1.0])


def fast(q):
    qs = TRANS[1:7].copy()
    qs[:, :3, :3] = qs[:, :3, :3] @ Rotation.from_rotvec(J * q[:, None]).as_matrix()
    p = TRANS[0]
    for i in range(6):
        p = p @ qs[i]
        qs[i] = p
    return p @ TIP, qs


def ik(desired, q0):
    q = np.array(q0, float)
    for it in range(22):
        tcp, m = fast(q)
        e = desired[:3, 3] - tcp[:3, 3]
        r = Rotation.from_matrix(desired[:3, :3] @ tcp[:3, :3].T).as_rotvec()
        if e @ e < 1e-10 and r @ r < 1e-9:
            if max(abs(q)) > 2 * np.pi - 0.002:
                return
            return q
        axis = (m[:, :3, :3] @ J[:, :, None])[:, :, 0]
        p = tcp[:3, 3] - m[:, :3, 3]
        jac = np.column_stack((np.cross(axis, p), axis)).T
        try:
            dq = np.linalg.solve(jac, np.concatenate((e, r)))
        except np.linalg.LinAlgError:
            return
        q += dq / max(1, max(abs(dq)) / 0.53)
        if it > 9 and e @ e > 0.02:
            return


@lru_cache(maxsize=256)
def pad(width_mm):
    p = poses(target(Q0, min(0.14, width_mm * 0.001)))
    center = (p["left_inner_finger_pad"][:3, 3] + p["right_inner_finger_pad"][:3, 3]) * 0.5
    return p["tcp"][:3, :3].T @ (center - p["tcp"][:3, 3])


def pose(xy, z, angle, w, tilt=0.0, side=0.0):
    a = rot(angle)
    r = np.eye(3)
    r[:2, :2] = a
    if tilt:
        u = np.array([-np.sin(side), np.cos(side), 0.0])
        r = Rotation.from_rotvec(-tilt * u).as_matrix() @ r
    v = np.eye(4)
    v[:3, :3] = r @ DOWN
    v[:3, 3] = np.r_[xy, z] - v[:3, :3] @ pad(round(w * 1000))
    return T @ v


def center(q, w):
    p = INV @ fast(q)[0]
    return p[:3, 3] + p[:3, :3] @ pad(round(w * 1000))


def axis_angle(q):
    p = INV @ fast(q)[0]
    return np.arctan2(-p[1, 0], -p[0, 0])


@dataclass
class Way:
    phase: str
    q: np.ndarray
    width: float
    nominal: float
    settle: float = 0.0

    def __iter__(self):
        return iter((self.q, self.width))


def samples(a, b, step=0.04):
    n = max(1, int(np.ceil(np.max(np.abs(a - b)) / step)))
    return np.linspace(a, b, n + 1)[1:]


# Convex physical shapes in link frames. Keep extremal vertices of each link for clearance queries.
def vertices():
    out = []
    directions = np.array([xyz for xyz in itertools.product([-1, 0, 1], repeat=3) if any(xyz)])
    for nm, g in robot_shapes():
        if nm in ("base_link", "shoulder_link"):
            continue
        if "vertices" in g:
            v = np.array(g["vertices"])
            v = v[np.unique(np.argmax(np.einsum("ij,kj->ik", v, directions), axis=0))]
        else:
            v = np.array(list(itertools.product([-0.5, 0.5], repeat=3))) * g["size"]
        p = shape_pose(g)
        out.append((nm, v @ p[:3, :3].T + p[:3, 3]))
    return out


SHAPES = vertices()


class Arm:
    def __init__(self, margin=0.001):
        self.guard = Guard(stand_margin=margin)
        self.reason = ""

    def close(self):
        self.guard.close()

    def clear(self, q, w, nq, nw):
        self.reason = self.guard.path(target(q, w), target(nq, nw))
        return not self.reason

    def check(self, q, w, seq):
        for b in seq:
            if not self.clear(q, w, b.q, b.nominal):
                return False
            q, w = b.q, b.nominal
        return True

    def direct(self, q, w, xy, h, a, tilt=0, side=0):
        return ik(pose(xy, h, a, w, tilt, side), q)

    def plan_angles(self, q, w, xy, h, a):
        phi = axis_angle(q)
        a = phi + wrap(a - phi)
        for angle in (a, a + np.pi, a - np.pi):
            r = self.direct(q, w, xy, h, angle)
            if r is not None:
                yield r, angle


def clouds(qs, widths):
    angles = np.interp(widths, np.linspace(0, 0.14, 141), OPENING)
    transforms = fk(qs, angles)
    for nm, v in SHAPES:
        p = INV @ transforms[nm]
        yield nm, v @ np.swapaxes(p[:, :3, :3], -1, -2) + p[:, :3, 3][:, None, :]


OPENING = [pre(target(Q0, i * 0.001)[6]) for i in range(141)]
