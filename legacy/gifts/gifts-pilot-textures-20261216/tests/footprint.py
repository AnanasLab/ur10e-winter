"""Double precision convex clipping for evaluation, stable down to submillimetre errors."""

import numpy as np


def area(poly):
    x, y = poly.T
    return 0.5 * float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())


def overlap(a, b):
    # Sutherland-Hodgman, operating on the actual polygons in SI units.
    a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
    if min(len(a), len(b)) < 3:
        return 0.0
    aa, ab = abs(area(a)), area(b)
    sign = 1.0 if ab > 0 else -1.0
    ab = abs(ab)
    if min(aa, ab) < 1.0e-13:
        return 0.0
    pts = a
    for j, end in enumerate(b):
        start = b[j - 1]
        x, y = (end - start) * sign
        depth = x * (pts[:, 1] - start[1]) - y * (pts[:, 0] - start[0])
        inside = depth >= -1.0e-14
        if inside.all():
            continue
        if not inside.any():
            return 0.0
        clip = []
        for i, p in enumerate(pts):
            if inside[i] != inside[i - 1]:
                t = depth[i - 1] / (depth[i - 1] - depth[i])
                clip.append(pts[i - 1] + np.clip(t, 0.0, 1.0) * (p - pts[i - 1]))
            if inside[i]:
                clip.append(p)
        pts = np.array(clip)
    intersection = min(abs(area(pts)), aa, ab)
    return intersection / max(1.0e-15, aa + ab - intersection)
