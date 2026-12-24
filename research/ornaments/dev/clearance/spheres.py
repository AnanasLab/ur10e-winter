"""Voting for spheres touching the floor; joint fit to silhouette tangencies."""
import numpy as np
import cv2
from vision import Z, lookup, direction, grid

RADII = 0.0025 * np.arange(9, 20)
T = direction(np.linspace(0, 2 * np.pi, 80, endpoint=False))[:, :2]


def evidence(c, vote_centres=True):
    roi = np.array([[x, y, z] for x in [0.005, 0.655] for y in [-0.27, 0.27] for z in [0, 0.10]])
    im, off = c.crop(roi, 10)
    if not im.size:
        return None
    edge = cv2.Canny(cv2.GaussianBlur(im, (3, 3), 0.65), 45, 108, L2gradient=True)
    heat = cv2.GaussianBlur(edge.astype("f") / 255, (5, 5), 0.97)
    if not vote_centres:
        return c, off, heat, None
    y, x = np.nonzero(edge)
    grey = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)[y, x]
    dy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)[y, x]
    norm = np.maximum(1, np.hypot(dx, dy))
    gradients = np.stack((dx / norm, dy / norm), 1)
    uv = np.stack((x, y), 1) + off
    xy = c.intersect(uv, 0.039)
    use = (xy[:, 0] > -0.02) & (xy[:, 0] < 0.69) & (abs(xy[:, 1]) < 0.31)
    # The tangent plane passes through the camera centre and is normal to
    # the edge, so a centre has signed distance +/- r from this plane.
    v = (uv[use] - c.K[:2, 2]) / c.K[[0, 1], [0, 1]]
    rays = np.c_[v, np.ones(len(v))] @ c.R.T
    g = gradients[use]
    normal = np.c_[g, -(v * g).sum(1)] @ c.R.T
    normal /= np.maximum(1e-6, np.linalg.norm(normal, axis=1, keepdims=True))
    foot = c.o - c.o[2] * rays / rays[:, 2:3]
    base = rays / rays[:, 2:3]
    slopes = normal - base * normal[:, 2:3]
    votes = np.array([base + slopes, base - slopes]).reshape(-1, 3)
    foot = np.concatenate([foot, foot], axis=0)
    hist = []
    for r in RADII:
        coords = ((foot[:, :2] + r * votes[:, :2] + [0, 0.28]) / 0.003).astype(np.int32)
        idx = coords[:, 0] * 188 + coords[:, 1]
        idx = idx[(idx >= 0) & (idx < 220 * 188)]
        h = np.bincount(idx, minlength=220 * 188).reshape(220, 188).astype("f")
        hist.append(cv2.GaussianBlur(h, (5, 5), 0.88) / r)
    return c, off, heat, np.stack(hist)


def contour(c, p, r, unit=T):
    # Tangent rays in normalized camera coordinates. Project the 3D circle
    # of tangency, not a circle of constant pixel radius.
    v = c.o - p
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    n = v / length
    a = np.cross(n, c.R[:, 0])
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.cross(n, a)
    h = r[:, None] / length
    w = a[:, None] * unit[:, 0, None] + b[:, None] * unit[:, 1, None]
    return c.project(p[:, None] + r[:, None, None] * (n[:, None] * h[:, None] + w * np.sqrt(1 - h[:, None]**2)))


def score(evs, p, fast=False):
    scores = []
    for c, off, im, _ in evs:
        uv = contour(c, p, p[:, 2], T[::2 if fast else 1]) - off
        offcenter = uv - (c.project(p) - off)[:, None]
        step = offcenter / np.maximum(np.linalg.norm(offcenter, axis=2, keepdims=True), 1)
        peak = lookup(im, uv)
        # Count arcs, not peak strength: a printed line inside the ball
        # should not outvote a long but lower-contrast exterior contour.
        outer = lookup(im, uv + 3.1 * step)
        arc = np.clip((peak - 0.12) * 9, 0, 1) * np.clip((0.19 - outer) * 9, 0, 1)
        scores.append(arc.mean(1))
    return np.array(scores).T


def vote(evs):
    H = sum(x[-1] for x in evs)
    peaks = np.array([h == cv2.dilate(h, np.ones((9, 9), np.uint8)) for h in H])
    k, x, y = np.nonzero(peaks)
    p = np.stack([0.003 * (x + 0.5), 0.003 * (y + 0.5) - 0.28, RADII[k]], 1)
    peaks = (p[:, 0] > p[:, 2] - 0.01) & (p[:, 0] < 0.665 - p[:, 2]) & (abs(p[:, 1]) < 0.28 - p[:, 2])
    p = p[peaks][np.argsort(-H[k, x, y][peaks])[:320]]
    return p


def spheres(evs, threshold=1.0):
    p = vote(evs)
    if not len(p):
        return []
    s = score(evs, p, True).sum(1)
    coarse = []
    for i in np.argsort(-s):
        if s[i] < 0.48 or len(coarse) >= 26:
            break
        if all(np.linalg.norm(p[i] - q) > 0.007 for q in coarse):
            coarse.append(p[i])
    if not coarse:
        return []
    p = np.array(coarse)
    for stride, radii in [(0.0015, [-0.0025, 0, 0.0025]), (0.0006, [0])]:
        g = grid(2 * stride, 2 * stride, stride)
        pts = p[:, None] + (g[:, None] + np.array(radii)[:, None] * Z).reshape(-1, 3)
        vals = score(evs, pts.reshape(-1, 3), stride > 0.001)
        s = vals.sum(1).reshape(pts.shape[:2])
        j = np.argmax(s, axis=1)
        p = pts[np.arange(len(p)), j]
        s = s.max(1)
    out = []
    for i in np.argsort(-s):
        if s[i] < threshold:
            break
        if 0.022 < p[i, 2] < 0.048 and all(np.linalg.norm(p[i] - q) > 0.94 * (q[2] + p[i, 2]) for q, _ in out):
            p[i, 2] = 0.0025 * round(p[i, 2] / 0.0025)
            out.append((p[i], s[i]))
    return out


def local(evs, p):
    # Radius is known from the encoders. Look also where a low-contrast
    # sphere would fail to generate a global Hough maximum.
    for a, b, h in [(0.063, 0.033, 0.003), (0.003, 0.003, 0.00075)]:
        pts = p + grid(a, b, h)
        response = score(evs, pts, True).sum(1)
        p = pts[response.argmax()]
    return p, response.max()


def tracks(snaps):
    """Estimate mid-swing and half-amplitude, not the last instantaneous centre.

    The pole often points into the table. As the sphere rocks about it,
    the centre describes a short arc, mainly along the X axis of the table.
    Only seed tracks from recent detections, never from a cached grasp.
    """
    accepted = []
    for pt in (p for frame in snaps[:-5:-1] for p in frame):
        if any(np.linalg.norm(pt[:2] - p[:2]) < p[2] + pt[2] - 0.008 for p in accepted):
            continue
        ps = np.array([q for frame in snaps for q in frame if pt[2] == q[2]
                       and abs(pt[0] - q[0]) < 0.084 and abs(pt[1] - q[1]) < 0.036])
        if len(ps) < 4:
            continue
        x, y, _ = np.median(ps, axis=0)
        ps = ps[(abs(ps[:, 1] - y) < 0.018) & (abs(ps[:, 0] - x) < 0.051)]
        if len(ps) < 4:
            continue
        p = (ps.max(0) + ps.min(0)) / 2
        p[1] = np.median(ps[:, 1])
        accepted.append(p)
        yield p, np.ptp(ps[:, 0]) / 2, pt
