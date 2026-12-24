"""Multi-camera fitting of white CAD parts, in table coordinates (mm)."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from arm import DEG, TABLE, Z, ry, rz
from sorbonne.model import RIG

cv.setNumThreads(1)
HEIGHT = {"base": 24.0, "scarf": 25.5, "hat": 26.0, "pompom": 26.0, "earmuffs": 20.0}
RAD = {"base": 38.0, "scarf": 29.0, "hat": 24.5, "pompom": 23.0, "earmuffs": 22.0}
KEYS = list(HEIGHT)


class View:
    def __init__(self, k, rgb, meta):
        self.key = k
        self.im = rgb
        T = np.linalg.inv(TABLE) @ meta["T_base_camera"]
        self.c = T[:3, 3] * 1000
        self.r = T[:3, :3]
        self.K = np.asarray(meta["K"], float)
        self.D = np.asarray(RIG[k]["D"], float)

    def uv(self, p):
        xyz = (p - self.c) @ self.r
        return cv.projectPoints(xyz.reshape(-1, 3), np.zeros(3), np.zeros(3), self.K, self.D)[0].reshape(
            xyz.shape[:-1] + (2,)
        )

    def grid(self, pts):
        return cv.remap(self.im, self.uv(pts).astype("f"), None, cv.INTER_LINEAR)


def views(o):
    return [View(k, im, o["frames"][k]) for k, im in o["images"].items()]


def find(cams):
    """Peak detection on a plane passing through the rounded cores of the parts."""
    step = 2
    y, x = np.mgrid[-275:275:step, -655:655:step]
    pts = np.stack((x, y, np.full_like(x, 26)), axis=2).astype("f")
    scores = []
    for v in cams:
        q = v.grid(pts)
        signal = q[:, :, 0] * 0.63 + q[:, :, 1] * 0.37
        m = np.median(signal[signal > 25]) if (signal > 25).any() else 120
        scores.append(np.clip((signal - m - 20) / 64, 0, 1))
    s = np.sort(scores, axis=0)
    a = s[-2] * 0.74 + s[-3] * 0.26
    b = cv.GaussianBlur(a, (0, 0), 3.6)

    def peaks(image, threshold):
        d = cv.distanceTransform((image > 0.35).astype("uint8"), cv.DIST_L2, 5)
        z = cv.GaussianBlur(d, (0, 0), 1.2) + image * 4
        iy, ix = np.where((z == cv.dilate(z, np.ones((25, 25), np.uint8))) & (z > threshold))
        return sorted(zip(iy, ix), key=lambda p: -z[p])

    candidates = []
    for i, j in peaks(b, 8.3):
        mask = (x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < 42**2
        xy = np.average(pts[mask, :2], axis=0, weights=b[mask])
        r = np.sqrt(a[mask].sum() / np.pi) * step
        if (
            np.any(abs(xy) > [642, 266])
            or r < 15
            or any(np.linalg.norm(xy - c[:2]) < 55 for c in candidates)
        ):
            continue
        candidates.append(np.r_[xy, r])
    # A head touching a larger neighbour can merge with its distance peak.
    # Cut out the first set of cores and check the remaining lobes separately.
    residual = b.copy()
    for c in candidates:
        residual[(x - c[0]) ** 2 + (y - c[1]) ** 2 < 37**2] = 0
    extra = []
    for i, j in peaks(residual, 11):
        c = pts[i, j, :2]
        if np.any(abs(c) > [642, 266]) or any(np.linalg.norm(c - a) < 50 for a in extra):
            continue
        if 52 < min((np.linalg.norm(c - a[:2]) for a in candidates), default=np.inf) < 85:
            extra.append(c)
    return [c[:2] for c in candidates], extra


# Tabulated CAD support functions. A silhouette tangent in the image
# defines a plane through the camera, tangent to the 3-D convex hull.
with np.load(Path(__file__).with_name("guide.npz")) as lib:
    CAD = {k: lib[k].astype("f") * 0.01 for k in lib}


def support(f, n):
    # Flatten the normal quantised to a 65³ lattice with the origin at (32,32,32).
    return CAD[f][(np.rint(n * 32).astype("i") @ [4225, 65, 1]) + 137312]


angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
DIR = np.stack([np.cos(angles), np.sin(angles)], axis=1)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Patch:
    def __init__(self, v, ctr):
        self.key = v.key
        self.o = ctr
        self.a = unit(ctr - v.c)
        self.dist = np.linalg.norm(ctr - v.c)
        u = unit(np.cross(v.r[:, 1], self.a))
        self.uv = np.array([u, np.cross(self.a, u)])
        self.scale = v.K[0, 0] / self.dist
        # Calibrated perspective: work in a metric plane normal to the central ray.
        # Ray samples on an undistorted local chart.
        t = angles[:, None] + np.arange(4)[None, :] * (np.pi / 80)
        dirs = np.c_[np.cos(t.ravel()), np.sin(t.ravel())]
        rad = np.arange(0, 66, 0.5)
        pts = ctr + (dirs @ self.uv)[:, None, :] * rad[None, :, None]
        rgb = v.grid(pts.astype("f"))
        g = cv.addWeighted(rgb[:, :, 0], 0.68, rgb[:, :, 1], 0.32, 0).astype("f")
        self.dirs = dirs
        self.g = g
        self.rad = rad

    def extract(self):
        g = self.g
        d = self.dirs
        rad = self.rad
        bg = np.median(g[:, -15:])
        fg = np.percentile(g[:, 8:38], 80)
        if fg < max(132, bg + 17):
            return
        # Negative radial derivative, with a bias against edges inside the object.
        sigma = np.clip(1.2 / self.scale, 1.1, 3.8)
        s = cv.GaussianBlur(g, (0, 1), sigma)
        grad = -np.gradient(s, axis=1) * sigma
        outside = np.clip((bg + 52 - np.roll(s, -9, axis=1)) / 37, 0.1, 1)
        merit = grad * outside * np.clip((rad - 6) / 8, 0, 1) * np.clip((60 - rad) / 10, 0, 1)
        idx = np.argmax(merit, axis=1).clip(1, len(rad) - 2)
        ii = np.arange(len(d))
        val = merit[ii, idx]
        shift = (
            (grad[ii, idx + 1] - grad[ii, idx - 1])
            * 0.5
            / np.maximum(0.05, 2 * grad[ii, idx] - grad[ii, idx + 1] - grad[ii, idx - 1])
        )
        rr = rad[idx] + shift.clip(-1, 1) * 0.5
        # Suppress isolated outliers and keep rays with a clear object/background edge.
        med = np.median(np.stack([np.roll(rr, shift) for shift in range(-4, 5)]), 0)
        ok = (val > 4) & (abs(rr - med) < 2.5)
        if ok.sum() < 60:
            return
        z = (rr[ok, None] * d[ok]) @ DIR.T
        h = z.max(axis=0)
        if np.max(h) > 59 or np.std(h + np.roll(h, 20)) > 16:
            return
        self.n = unit(DIR @ self.uv - h[:, None] / self.dist * self.a)
        self.b = (self.n @ self.a) * (-self.dist)
        return self


def patches(cams, c):
    ps = []
    for v in cams:
        uv = v.uv(c)
        h, w = v.im.shape[:2]
        if (uv < [1, 1]).any() or (uv > [w - 1, h - 1]).any() or v.r[:, 2] @ (c - v.c) < 100:
            continue
        a = Patch(v, c).extract()
        if a:
            ps.append(a)
    return ps


with np.load(Path(__file__).with_name("rest.npz")) as lib:
    REST = dict(lib)


@dataclass(eq=False)
class Part:
    f: str
    c: np.ndarray
    r: np.ndarray
    err: float
    margin: float
    n: int
    retry: bool = False

    @property
    def theta(self):
        return np.arccos(np.clip(self.r[2, 2], -1, 1)) / DEG

    @property
    def phi(self):
        return np.arctan2(self.r[1, 2], self.r[0, 2])

    @property
    def yaw(self):
        return np.arctan2(self.r[1, 0], self.r[0, 0])

    @property
    def up(self):
        return self.r[2, 2] > 0.985

    @property
    def xy(self):
        return self.c[:2]

    def __repr__(self):
        return f"{self.f}({self.c.round(1)} θ{self.theta:.0f} φ{(self.yaw if self.up else self.phi) / DEG:.0f} err{self.err:.2f} +{self.margin:.2f} n{self.n})"


@lru_cache(None)
def bank(f, upright):
    """Resting inclinations from Isaac plus a uniform azimuth sweep on the table."""
    a = np.array([[0, 0, HEIGHT[f], 0.16]])
    if not upright:
        a = np.vstack([a, REST[f]])
    th, g, h, p = np.repeat(a, 30, axis=0).T
    y = np.tile(np.arange(30) * DEG * 12, len(a))
    return rz(y) @ ry(th * DEG) @ rz(g * DEG), h, np.log(0.15 / np.minimum(p, 0.15))


class Fit:
    def __init__(self, ps):
        self.o = ps[0].o
        self.n = np.vstack([p.n for p in ps]).astype("f")
        self.s = np.repeat([np.clip(p.scale, 0.48, 1.3) for p in ps], len(DIR)).astype("f")
        self.b = np.concatenate([p.b for p in ps]).astype("f") + 0.30 / self.s
        self.xy = self.n[:, :2].copy()
        self.xx = np.column_stack(
            [self.xy[:, 0] ** 2, self.xy[:, 1] ** 2, self.xy[:, 0] * self.xy[:, 1]]
        )
        self.pinv = np.linalg.pinv(self.xy)

    def solve(self, f, r, h, prior, fine=False):
        # For a fixed orientation and support height, translation is linear.
        z = h.astype("f") - self.o[2].astype("f")
        d = self.b - support(f, self.n @ r.astype("f")) - z[:, None] * self.n[:, 2]
        xy = d @ self.pinv.T
        for scale in [3, 1.5, 0.9, 0.65, 0.6] if fine else [3, 1.6]:
            v = (d - xy @ self.xy.T) * self.s
            w = self.s / (scale**2 + v * v)
            a, b, c = (w @ self.xx).T
            x, y = ((w * d) @ self.xy).T
            xy = np.column_stack((x * b - y * c, y * a - x * c)) / (a * b - c * c)[:, None]
        v = (d - xy @ self.xy.T) * self.s
        cost = np.mean(np.log1p(v * v), axis=1) + 0.022 * prior
        return cost, np.column_stack([xy, z]) + self.o


def fit(cams, ctr, forms=KEYS, upright=False):
    ps = patches(cams, ctr)
    if not ps:
        return
    scene = Fit(ps)
    choices = []
    for f in forms:
        r, h, prior = bank(f, upright)
        cost, _ = scene.solve(f, r, h, prior)
        idx = np.argsort(cost)[:12]
        yaw = np.arange(-6, 7, 2) * DEG
        rr = (rz(yaw) @ r[idx, None]).reshape(-1, 3, 3)
        hh, pp = [np.repeat(a[idx], len(yaw)) for a in (h, prior)]
        loss, pos = scene.solve(f, rr, hh, pp, True)
        best = loss.argmin()
        dot = rr[:, :, 2] @ rr[best, :, 2]
        alt = loss[dot < 0.86].min(initial=10.0)
        choices.append((loss[best], f, pos[best], rr[best], alt))
    choices.sort(key=lambda t: t[0])
    e, f, c, r, alt = choices[0]
    if len(choices) > 1:
        alt = min(alt, choices[1][0])
    return Part(f, c, r, e, alt - e, len(ps))


def check(cams, f, c, r):
    """Estimate displacement (including height) of the last seat from visible arcs."""
    equations = []
    # Ignore lower arcs that can be occluded by the support or table.
    for v in cams:
        uv = v.uv(c)
        h, w = v.im.shape[:2]
        if np.any(uv < 15) or np.any(uv > [w - 15, h - 15]) or v.r[:, 2] @ (c - v.c) < 100:
            continue
        p = Patch(v, c)
        up = p.uv @ Z
        if np.linalg.norm(up) < 0.23:
            continue
        dirs = p.dirs @ p.uv
        n = unit(dirs - p.a * RAD[f] / p.dist)
        H = support(f, n @ r) / np.sum(dirs * n, axis=1)
        # Radial prediction is the intersection of silhouette tangent half-planes.
        ratio = H[:, None] / np.maximum(0.05, p.dirs @ p.dirs.T)
        j = ratio.argmin(axis=0)
        rho = ratio.min(axis=0)
        proj = np.sum(n[j] * dirs, axis=1)
        ok = ((p.dirs[j] @ unit(up)) > 0.4) & (proj > 0.7)
        g = cv.GaussianBlur(p.g, (0, 1), np.clip(1.2 / p.scale, 1.1, 3.8))
        grad = -np.gradient(g, axis=1) / p.scale
        band = abs(p.rad - rho[:, None]) < 14
        idx = np.argmax(grad * band, axis=1)
        ii = np.arange(len(idx))
        value = grad[ii, idx]
        dx = (p.rad[idx] - rho + 0.31 / p.scale) * proj
        ok &= (value > 3) & (g[ii, idx - 5] > 115)
        if ok.sum() > 12:
            equations.append(
                np.column_stack([n[j][ok], dx[ok], np.minimum(1.4, p.scale) * np.ones(ok.sum())])
            )
    if len(equations) < 2:
        return
    a = np.vstack(equations)
    A = a[:, :3]
    b = a[:, 3]
    s = a[:, 4]
    delta = np.zeros(3)
    for scale in [2.5, 1.4, 1.2]:
        weights = s / (1 + ((b - A @ delta) * s / scale) ** 2)
        delta = np.linalg.solve((A.T * weights) @ A + np.eye(3) * 0.4, A.T @ (weights * b))
    return delta, np.mean(abs(b - A @ delta) * s < 2.1), len(equations)
