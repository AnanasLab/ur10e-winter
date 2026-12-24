"""Test the top of an upright torso independently of its outer silhouette."""
import cv2 as cv
import numpy as np
from vision import fit, check, DEG


# Sample the top of the cup on a metric grid. The centre of the pin
# is ~47 mm above the table, the lip at 48 mm and the shoulder at 42 mm.
_y, _x = np.mgrid[-40:41, -40:41]
_xy = np.stack((_x, _y, np.zeros_like(_x)), axis=2).astype("f")
_radius = np.linalg.norm(_xy[13:-13, 13:-13, :2], axis=2)
_dist = np.hypot(*np.mgrid[-13:14, -13:14])


def kernel(lo, hi):
    band = ((_radius >= lo) & (_radius <= hi)).astype("f")
    return band / band.sum()


RIM, INNER, OUTER = kernel(18, 21), kernel(12, 16), kernel(24, 27)
PIN, FLOOR = kernel(0, 3), kernel(6, 10)


def ring(v, c, radius=7):
    o = np.r_[c[:2], 47.0]
    ray = v.c - o
    if ray[2] < 0.55 * np.linalg.norm(ray):
        return
    q = v.uv(o)
    if np.min(q) < 28 or np.min(v.im.shape[:2][::-1] - q) < 28:
        return
    rgb = v.grid((_xy + o).astype("f"))
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("f")

    def score(k):
        return cv.matchTemplate(g, k, cv.TM_CCORR)

    rim = score(RIM)
    inner, outer = rim - score(INNER), rim - score(OUTER)
    pin = score(FLOOR) - score(PIN)
    # A saturated patch can have a bright boundary but no visible pin.
    strength = (np.clip(inner, -10, 12) + np.clip(outer, -10, 12)
                + np.clip(pin, -10, 17) - 0.75 * _dist)
    i, j = np.unravel_index(strength.argmax(), strength.shape)
    if (rim[i, j] < 150 or outer[i, j] < 10 or inner[i, j] < -4
            or pin[i, j] < 6 or _dist[i, j] > radius):
        return
    return o[:2] + [j - 13, i - 13], inner[i, j] > 4 and pin[i, j] > 9


def upright(cams, p):
    # A bad tilt moves the estimated centre. Re-centre the silhouette
    # search on the independent top features before estimating yaw.
    unique = list({v.key: v for v in reversed(cams)}.values())
    rough = [h[0] for v in unique if (h := ring(v, p.c, 11)) is not None]
    if not rough:
        return
    anchor = np.r_[np.median(rough, axis=0), 25.5]
    u = fit(unique, anchor, ["scarf"], upright=True)
    if u is None or u.err > 1.75 or np.linalg.norm(u.xy - p.xy) > 10:
        return
    # Compare costs on the same cameras. A survey adds older wrist views
    # that can make the inverted fit look better on a different set of rays.
    if u.err > p.err + 0.4:
        if len(unique) == len(cams):
            return
        alt = fit(unique, anchor, ["scarf"])
        if alt is None or u.err > alt.err + 0.4:
            return
    # Extra shots from the same camera must not count twice.
    hits = {}
    for v in unique:
        h = ring(v, u.c)
        if h is not None:
            hits[v.key] = h
    if len(hits) < 2 and any(strong for _, strong in hits.values()):
        # The pin spans only a few pixels. Check the same radii on a
        # half-cell offset grid if the contrast depends on sampling phase.
        for v in unique:
            if v.key in hits:
                continue
            h = ring(v, u.c + [0.5, 0.5, 0.0], 6)
            if h is not None:
                hits[v.key] = h
    if len(hits) < 2:
        return
    pairs = [xy for xy, strong in hits.values() if strong
             and sum(np.linalg.norm(xy - z) < 6 for z, _ in hits.values()) >= 2]
    if not pairs:
        return
    d = check(unique, u.f, u.c, u.r)
    if not d or d[1] < 0.64 or np.linalg.norm(d[0]) > 4.5:
        return
    xy = u.xy + 0.65 * d[0][:2]
    centre = np.median([z for z, _ in hits.values()], axis=0)
    if np.linalg.norm(xy - centre) > 4.5:
        return
    u.c[:2] = 0.6 * xy + 0.4 * centre
    u.pin = True
    return u


def repeats(cams, p):
    # Check the pose on a fresh exposure without inheriting the first fit.
    u = upright(cams, p)
    if u is None or np.linalg.norm(u.xy - p.xy) > 3.0:
        return False
    # The two handles are symmetric, so the grasp axis is modulo pi.
    return abs(u.r[:, 0] @ p.r[:, 0]) > np.cos(14 * DEG)
