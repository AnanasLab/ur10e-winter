"""Multi-view geometry. Distances in table coordinates, colours in RGB."""
import numpy as np
import cv2
from sorbonne.model import RIG
from motion import TABLE, Z
from functools import lru_cache


@lru_cache(maxsize=8)
def rectify(name, shape, params):
    k = np.array(params).reshape(3, 3)
    return cv2.initUndistortRectifyMap(k, np.array(RIG[name]["D"]), None, k, shape, cv2.CV_16SC2)

cv2.setNumThreads(1)


def direction(a):
    return np.stack((np.cos(a), np.sin(a), a * 0), -1)


class Camera:
    def __init__(self, obs, name):
        self.name = name
        self.rgb = obs["images"][name]
        f = obs["frames"][name]
        self.K = np.array(f["K"])
        if any(RIG[name]["D"]):
            maps = rectify(name, self.rgb.shape[:2][::-1], tuple(self.K.ravel()))
            self.rgb = cv2.remap(self.rgb, *maps, cv2.INTER_LINEAR)
        self.time = f["capture"]
        t = np.linalg.solve(TABLE, f["T_base_camera"])
        self.o, self.R = t[:3, 3], t[:3, :3]
        self.P = self.K @ self.R.T
        self.h, self.w = self.rgb.shape[:2]

    def project(self, p):
        v = (p - self.o) @ self.P.T
        return v[..., :2] / v[..., 2:3]

    def intersect(self, uv, z):
        v = (uv - self.K[:2, 2]) @ np.linalg.inv(self.P)[:, :2].T + self.R[:, 2]
        return self.o + v * ((z - self.o[2]) / v[..., 2])[..., None]

    def crop(self, p, pad):
        uv = self.project(p).reshape(-1, 2)
        a, b = np.maximum(0, (uv.min(0) - pad).astype(int))
        c, d = np.minimum([self.w, self.h], (uv.max(0) + pad + 1).astype(int))
        return self.rgb[b:max(b, d), a:max(a, c)], np.array([a, b])


def cameras(obs):
    return [Camera(obs, n) for n in obs["images"]]


def lookup(img, uv):
    xy = np.asarray(uv, np.float32).reshape(uv.shape[0], -1, 2)
    return cv2.remap(img, xy, None, cv2.INTER_LINEAR).reshape(uv.shape[:-1])


def grid(dx, dy, step):
    g = np.mgrid[-dx:dx + 0.1 * step:step, -dy:dy + 0.1 * step:step]
    return np.column_stack((g[0].ravel(), g[1].ravel(), np.zeros(g[0].size)))


def warm(rgb):
    r, g, b = cv2.split(rgb.astype("f"))
    return np.clip(np.minimum(r - b, 1.4 * (g - b)) / 35, 0, 1)


def crown(views):
    # Profile of the bare tapered leader and its gold collar, seen end to end.
    candidates = grid(0.035, 0.008, 0.001) + [-0.272, -0.012, 0.596]
    scores = {}
    for c in views:
        v, off = c.crop(candidates[::8], 145)
        if not v.size:
            continue
        a = np.arctan2(c.o[1] + 0.012, c.o[0] + 0.272) + np.pi / 2
        z = np.arange(0.002, 0.044, 0.002)
        contour = (0.0135 - 0.14 * z)[:, None] * direction(a)
        outline = np.concatenate([Z * z[:, None] + s * contour for s in [-1, 1]])
        inside = outline * [0.6, 0.6, 1]
        outside = outline * [1.45, 1.45, 1]
        gold = warm(v)
        edges = cv2.GaussianBlur(cv2.Canny(v, 30, 65).astype("f") / 110, (5, 5), 0.95)
        uv = lambda d: c.project(candidates[:, None, :] + d) - off
        colour = lookup(gold, uv(inside)) - lookup(gold, uv(outside))
        scores[c.name] = (lookup(edges, uv(outline)) + 0.5 * colour).mean(1)
    # The moving views may clip the leader at the frame boundary. Only
    # use them to refine a match supported by both fixed views.
    if not {'left', 'right'} <= scores.keys():
        return None
    total = sum(v if k in ('left', 'right') else 0.3 * v for k, v in scores.items())
    j = total.argmax()
    if min(scores['left'][j], scores['right'][j]) < 0.48:
        return None
    return candidates[j]


def star_heat(views):
    # Several separated height slices of the same upright object must agree.
    p = grid(0.26, 0.205, 0.005) + [0.33, 0, 0]
    scores = []
    for c in views:
        img, off = c.crop(np.concatenate([p[::20], p[::20] + 0.2 * Z]), 50)
        if not img.size:
            continue
        textured = cv2.Canny(img, 35, 85).astype("f") / 255
        heat = cv2.blur(textured + warm(img) * 0.35, (14, 14))
        h = lookup(heat, c.project(p[:, None] + np.arange(0.01, 0.20, 0.01)[:, None] * Z) - off)
        scores.append(h.mean(1) + np.minimum.reduce([h[:, :5].mean(1), h[:, -4:].mean(1), h[:, 6:13].mean(1)]))
    return p, np.sum(scores, 0)


def star_mesh():
    t = np.arange(10) * np.pi / 5
    r = np.where(np.arange(10) % 2, 0.44, 1)
    xz = np.stack([r * 0.07886 * np.sin(t), 0.108 + r * 0.093 * np.cos(t)], 1)
    t = np.linspace(0, 1, 16, endpoint=False)
    edge = (xz[:, None, :] * (1 - t[:, None]) + np.roll(xz, 1, axis=0)[:, None, :] * t[:, None]).reshape(-1, 2)
    return edge

OUTLINE = star_mesh()


def star_maps(views, p):
    maps = []
    for c in views:
        img, off = c.crop(np.vstack([p, p + 0.20 * Z]), 250)
        if not img.size:
            continue
        e = cv2.Canny(img, 42, 90).astype("f") / 255
        m = warm(img)
        maps.append((c, off, cv2.GaussianBlur(e + 0.25 * m, (7, 7), 1.25), cv2.blur(e + 0.26 * m, (15, 15))))
    return maps


def star_score(maps, poses, coarse):
    a = poses[:, 2]
    p = poses[:, None] * [1, 1, 0]
    points = OUTLINE[::4 if coarse else 1]
    outline = p + direction(a)[:, None] * points[:, 0, None] + Z * points[:, 1, None]
    total = 0
    for c, off, edge, heat in maps:
        view_angle = np.arctan2(c.o[1] - p[0, 0, 1], c.o[0] - p[0, 0, 0])
        ring = p + direction(view_angle + np.arange(0, 6.27, 0.23)) * 0.021 + 0.002 * Z
        uv = c.project(outline) - off
        m = heat if coarse else edge
        shell = lookup(m, uv)
        body = lookup(m, c.project(p + (outline - p) * [0.73, 0.73, 1]) - off)
        outer = lookup(heat, c.project(p + (outline - p - 0.108 * Z) * 1.20 + 0.108 * Z) - off)
        collar = lookup(m, c.project(ring) - off)
        total = total + shell.mean(1) + 0.47 * body.mean(1) - 0.62 * outer.mean(1) + 0.72 * collar.mean(1)
    return total


def find_star(views):
    x, s = star_heat(views)
    if s.max() < 1.45:
        return None
    q = x[np.argmax(s)]
    maps = star_maps(views, q)
    levels = [(0.02, 0.01, 1.56, 0.13), (0.010, 0.005, 0.24, 0.08),
              (0.005, 0.0025, 0.12, 0.04), (0.002, 0.001, 0.04, 0.02)]
    for w, step, span, da in levels:
        angles = np.arange(-span, span + 0.5 * da, da)
        poses = (q + grid(w, w, step)[:, None] + angles[:, None] * Z).reshape(-1, 3)
        matches = star_score(maps, poses, step > 0.003)
        q = poses[matches.argmax()]
    if matches.max() < 1.7:
        return None
    return q * [1, 1, 0] + [0.0015, 0, 0.108], q[2]


def occupied(before, after, p, r):
    # Same viewpoint after retreat. Needle occlusion differs a lot between
    # cameras. Require a changed interior relative to an outer annulus.
    best = 0.0
    for old, c in zip(before, after):
        if (p - c.o) @ c.R[:, 2] < 0.1:
            continue
        uv = c.project(p)
        pix = c.K[0, 0] * r / np.linalg.norm(c.o - p)
        border = int(pix * 1.6) + 2
        img, off = c.crop(p, border)
        b, _ = old.crop(p, border)
        if min(img.shape[:2]) < border or b.shape != img.shape:
            continue
        y, x = np.indices(img.shape[:2])
        m = np.hypot(x + off[0] - uv[0], y + off[1] - uv[1]) / pix
        if np.count_nonzero(m < 0.7) < pix**2:
            continue
        change = np.abs(cv2.blur(img, (3, 3)).astype(float) - cv2.blur(b, (3, 3))).max(-1)
        df = np.clip((change - 15) / 26, 0, 1)
        inside = m < 0.78
        ring = 0.47 * df[(m > 1.17) & (m < 1.6)].mean()
        score = df[inside].mean() - ring
        if p[2] < 0.14:
            # On the lowest tier a fallen sphere can still cover the lower
            # half. Require the upper half too, weighting oblique views.
            up = c.project(p + r * Z) - uv
            dot = (x + off[0] - uv[0]) * up[0] + (y + off[1] - uv[1]) * up[1]
            upper = inside & (dot > 0.1 * pix * np.linalg.norm(up))
            if not upper.any():
                continue
            side = np.linalg.norm((c.o - p)[:2]) / np.linalg.norm(c.o - p)
            score = min(score, df[upper].mean() - ring) * min(1.0, side / 0.76)
        best = max(best, score)
    return best
