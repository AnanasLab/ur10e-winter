"""Localise the two halves of the joint, including partial occlusion."""
import numpy as np
import cv2
from vision import Z, lookup, direction


def red(rgb):
    r, g, b = cv2.split(rgb.astype("f"))
    return np.clip(np.minimum((r - 1.42 * g - 7) / 0.4, (r - 1.50 * b - 7) / 0.6) / np.maximum(r, 85), 0, 1)


def slant(r):
    return max(np.arctan2(s, r + h) + np.arccos(r / np.hypot(s, r + h))
               for s, h in [(0.0066, 0.00756), (0.00628, 0.00788)])


def pole(views, p):
    # A resting sphere and the rim touch the same plane. For each azimuth
    # sample the red cylinder, omitting points hidden by the sphere itself.
    r = p[2]
    theta = slant(r)
    a = np.arange(180) * np.pi / 90
    d = direction(a)
    u = d * np.sin(theta) - Z * np.cos(theta)
    points = p + u[:, None] * (r + np.array([0.002, 0.004, 0.006, 0.0078]))[:, None]
    total = np.zeros_like(a)
    for c in views:
        img, off = c.crop(p, int(1.7 * c.K[0, 0] * r / max(0.1, np.linalg.norm(c.o - p))) + 15)
        if not img.size:
            continue
        mask = red(img)
        v = c.o - p
        v /= np.linalg.norm(v)
        # Cross-section in the image of the cylinder.
        side = np.cross(u, v)
        side /= np.maximum(0.001, np.linalg.norm(side, axis=1, keepdims=True))
        front = np.cross(side, u)
        s = np.array([-0.005, 0, 0.005, -0.009, 0.009])
        depth = np.sqrt(np.maximum(0, 0.0066**2 - s[:, None]**2))
        sample = points[:, :, None, :] + side[:, None, None] * s[:, None] + front[:, None, None] * depth
        x = sample - p
        # Ray/sphere visibility, accounting for finite camera distance
        rays = sample - c.o
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        gap = np.sum(x * x, axis=-1) - np.maximum(0, np.sum(rays * x, axis=-1))**2 - r * r
        visible = np.clip(0.5 + gap / (0.004 * r), 0, 1)
        value = lookup(mask, c.project(sample) - off) * visible
        total = total + value[:, :, :3].mean((1, 2)) - 0.72 * value[:, :, 3:].mean((1, 2))
    j = np.argmax(total)
    return a[j], total[j]


def sites(top):
    # Approximate search windows from the shape of the tree, not detections.
    # A branch is not a target until its red hanger passes the image test.
    for r, h, n in [(0.231, 0.128, 7), (0.184, 0.280, 5), (0.137, 0.432, 4)]:
        for a in np.linspace(-0.09, np.pi + 0.09, n):
            yield top * [1, 1, 0] + direction(a) * r + Z * h


def shape(c, mid, ax, r=0.0066, h=0.00395, cup=False):
    # Contrast of a filled cylinder relative to its immediate exterior.
    n = np.cross(c.o - mid, ax)
    n /= np.linalg.norm(n)
    s = np.cross(n, ax)
    t = np.linspace(0, 2 * np.pi, 20)[:, None]
    rim = n * np.sin(t) + s * np.cos(t)
    if cup:
        profile = [(8.0, 0), (9.0, 0.92), (9.0, 4.28), (7.0, 9.2)]
        ring = np.vstack([rim * R * 0.001 + ax * (z - 4.6) * 0.001 for R, z in profile])
    else: ring = np.vstack([rim * r + h * ax, rim * r - h * ax])
    uv = c.project(mid + ring) - c.project(mid)
    half = int(np.max(np.abs(uv)) * 1.6) + 2
    size = 2 * half + 1
    img, off = c.crop(mid, half * 3)
    if any(v < size for v in img.shape[:2]):
        return
    def fill(scale):
        mask = np.zeros((size, size), np.float32)
        hull = cv2.convexHull(np.round(16 * (scale * uv + half)).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0, shift=4)
        return mask
    eps = 1 / max(half, 1)
    pos = fill(0.90 - eps)
    neg = fill(1.48) - fill(1.04 - eps)
    filt = pos / pos.sum() - 0.72 * neg / max(neg.sum(), 1.0)
    m = red(img)
    return c, off, cv2.filter2D(m, -1, filt, borderType=cv2.BORDER_CONSTANT)


def fit(maps, p, R, span, stride, n=5):
    m = p
    for h in stride:
        pts = m + np.mgrid[-n:n + 1, -n:n + 1, -n:n + 1].reshape(3, -1).T * h
        base = pts @ R[:3, :3].T + R[:3, 3]
        scores = np.array([lookup(im, c.project(base) - off) for c, off, im in maps])
        idx = np.argmax(scores.sum(0) - 0.16 * np.sum(((pts - p) / span)**2, axis=1))
        m = pts[idx]
    return m, scores[:, idx]


def sockets(views, top, far=False):
    found = []
    for pt in sites(top):
        angle = np.rad2deg(np.arctan2(*(pt - top)[1::-1]))
        if far:
            if not ((angle > 75 or angle < -150) and pt[2] > 0.18):
                continue
        elif angle < -12 or angle > 62:
            continue
        mid = pt + [0, 0.00060, 0.0046]
        maps = []
        for c in views:
            if (mid - c.o) @ c.R[:, 2] < 0.15:
                continue
            v = shape(c, mid, Z, cup=True)
            if v is not None and v[-1].max() > 0.09:
                maps.append(v)
        if not maps:
            continue
        m, ss = fit(maps, mid, np.eye(4), np.array([0.007, 0.007, 0.0055]), [0.0012, 0.0004])
        if ss.sum() > (0.48 if angle < -150 else 0.62):
            found.append((m - 0.0043 * Z, ss.sum()))
    return found


def in_hand(views, tcp, origin, eye):
    # The visible profile is centred half way along the neck. Fit to all
    # views looking at the pole, rather than averaging 2D centroids.
    R = tcp[:3, :3]
    ax = eye - origin
    ax /= np.linalg.norm(ax)
    mid = eye - 0.00394 * ax
    p = R @ mid + tcp[:3, 3]
    maps = []
    for c in views:
        if (c.o - p) @ (R @ ax) < np.linalg.norm(c.o - p) * 0.06:
            continue
        v = shape(c, p, R @ ax)
        if v is not None:
            maps.append(v)
    if len(maps) < 2:
        return None
    m, s = fit(maps, mid, tcp, 0.016, [0.0022, 0.00055], 8)
    if np.sum(s > 0.24) < 2 or s.sum() < 0.91:
        return None
    return m + 0.00394 * ax
