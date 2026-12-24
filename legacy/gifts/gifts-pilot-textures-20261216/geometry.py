"""Calibrated projections. Metric board coordinates are in metres, +Y toward the arm."""

import cv2 as cv
import numpy as np
from sorbonne.model import RIG, cameras, last, fk, table_pose, Q0 as Q0
from sorbonne import inside_limits

T = table_pose()
with np.errstate(all="ignore"):
    bounds = inside_limits(0)


class Project:
    def __init__(self, name, optical):
        r = RIG[name]
        self.name = name
        self.K = np.array(r["K"], float)
        self.D = np.array(r["D"], float)
        self.P = np.linalg.inv(optical) @ T
        self.C = np.linalg.inv(self.P)
        self.r = cv.Rodrigues(self.P[:3, :3])[0]
        self.t = self.P[:3, 3].copy()
        self.wh = np.array(r["size"])

    def pixels(self, xyz):
        return cv.projectPoints(
            np.ascontiguousarray(xyz, dtype=float).reshape((-1, 3)), self.r, self.t, self.K, self.D
        )[0].reshape(-1, 2)

    def project(self, xy, z):
        return self.pixels(np.column_stack((xy, np.broadcast_to(z, len(xy)))))

    def rays(self, uv):
        a = cv.undistortPoints(
            np.ascontiguousarray(uv, dtype=float).reshape(-1, 1, 2), self.K, self.D
        ).reshape(-1, 2)
        return np.einsum("ij,kj->ik", np.column_stack((a, np.ones(len(a)))), self.C[:3, :3])

    def xy(self, uv, z):
        d = self.rays(uv)
        return self.C[:2, 3] + d[:, :2] * ((z - self.C[2, 3]) / d[:, 2:3])

    @property
    def eye(self):
        return self.C[:3, 3]


def rig(q, per_camera=None):
    base = cameras(last(fk(q, 0)))
    if per_camera:
        for k, v in per_camera.items():
            if k in base and v is not None:
                base[k] = cameras(last(fk(v, 0)))[k]
    return {k: Project(k, c) for k, c in base.items()}


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def rect(center, size, a):
    return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * size @ rot(a).T + center


def wrap(a, period=np.pi):
    return (a + period / 2) % period - period / 2


def hull(points):
    return cv.convexHull(np.asarray(points, np.float32)).reshape(-1, 2).astype(float)


def box(poly):
    center, axes, angle = cv.minAreaRect(np.asarray(poly, np.float32))
    l, w = axes
    if w > l:
        l, w = w, l
        angle += 90
    return np.array(center), np.array([l, w]), wrap(np.deg2rad(angle))


def circles(center, r, n=48):
    a = np.arange(n) * 2 * np.pi / n
    return center + r * np.array([np.cos(a), np.sin(a)]).T
