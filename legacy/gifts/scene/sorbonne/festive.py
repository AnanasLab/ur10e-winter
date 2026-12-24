"""Shared SI geometry. Dynamic poses are at the centre of mass."""

import numpy as np
from functools import lru_cache

DESIGNS = ("fold", "window", "hex", "oval", "fir", "star")
BOXES = ("box", "fold", "window")
FORMS = ("box", "round", "heart", *DESIGNS, "tree", "ring")
RADIUS, BORE, CLEARANCE, COM = 0.2, 0.19, 0.12, 0.09


def circle(r, n=64):
    t = np.arange(n) * 2 * np.pi / n
    return r * np.column_stack([np.cos(t), np.sin(t)])


def polygon_stats(p):
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    a = cross.sum() / 2
    c = (cross[:, None] * (p + q)).sum(0) / (6 * a)
    var = (cross[:, None] * (p * p + p * q + q * q)).sum(0) / (12 * a) - c * c
    return abs(a), c, var


def heart(x, y):
    t = np.linspace(0.0, 1.0, 21)[:, None]

    def bez(a, b, c, d):
        return (
            (1 - t) ** 3 * a
            + 3 * t * (1 - t) ** 2 * b
            + 3 * t * t * (1 - t) * c
            + t**3 * d
        )

    p = np.vstack(
        [
            bez([0, 2.2], [1.7, 5.6], [4.5, 3.36], [4.5, 1.36]),
            bez([4.5, 1.36], [4.5, -0.4], [1.6, -2.75], [0, -4])[1:],
        ]
    )[::-1]
    p *= np.array([x * 0.5, y]) / np.ptp(p, axis=0)
    whole = np.vstack([p, p[-2:0:-1] * [-1, 1]])
    return p - polygon_stats(whole)[1]


@lru_cache(maxsize=512)
def outline(form, size):
    x, y, _ = size
    if form == "round":
        return circle(x / 2)
    if form == "heart":
        h = heart(x, y)
        return np.vstack([h, h[-2:0:-1] * [-1, 1]])
    if form == "oval":
        return circle(1) * [x / 2, y / 2]
    if form == "hex":
        return circle(1, 6) * [x / 2, y / np.sqrt(3)]
    if form == "star":
        a = np.pi / 2 + np.arange(10) * np.pi / 5
        p = np.column_stack((np.cos(a), np.sin(a))) * np.tile([1.0, 0.59], 5)[:, None]
        p *= [x, y] / np.ptp(p, axis=0)
        return p - polygon_stats(p)[1]
    if form == "fir":
        side = np.array(
            [
                [0, 1],
                [0.64, 0.22],
                [0.37, 0.22],
                [0.82, -0.27],
                [0.54, -0.27],
                [1, -0.79],
                [0.20, -0.79],
                [0.20, -1],
            ]
        )
        p = np.vstack([side, side[:0:-1] * [-1, 1]])[::-1] * [x / 2, y / 2]
        return p - polygon_stats(p)[1]
    if form in BOXES:
        return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [x / 2, y / 2]
    raise ValueError(form)


@lru_cache(maxsize=512)
def parts(form, size):
    """Non-overlapping convex parts of the same contour used by the evaluator."""
    p = outline(form, size)
    if form == "heart":
        h = heart(*size[:2])
        return h, (h * [-1, 1])[::-1]
    if form == "star":
        return (p[1::2],) + tuple(p[[i - 1, i, i + 1]] for i in range(0, 10, 2))
    if form == "fir":
        # Three levels of branches and a stem. The apex is p[-1].
        a = np.roll(p, 1, axis=0)
        return (a[[0, 1, -1]], a[[2, 3, -3, -2]], a[[4, 5, -5, -4]], a[[6, 7, -7, -6]])
    return (p,)


def volume(form, size):
    return polygon_stats(outline(form, tuple(size)))[0] * size[2]


def inertia(s):
    if s["form"] == "tree":
        return np.array([0.00705, 0.00705, 0.00270]) * (s["mass"] / 0.75)
    vx, vy = polygon_stats(outline(s["form"], tuple(s["size"])))[2]
    vz = s["size"][2] ** 2 / 12
    return s["mass"] * np.array([vy + vz, vx + vz, vx + vy])


def extrude(p, z0, z1):
    return np.vstack([np.column_stack([p, np.full(len(p), z)]) for z in (z0, z1)])


def hull(v):
    from scipy.spatial import ConvexHull

    h = ConvexHull(v)
    faces = h.simplices.copy()
    a, b, c = v[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * h.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return dict(type="mesh", vertices=v.tolist(), faces=faces.tolist())


def solids(s):
    form = s["form"]
    x, y, h = s["size"]
    if form == "ring":
        p = circle(1, 128)
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            yield hull(
                extrude(
                    np.array([a * BORE, a * RADIUS, b * RADIUS, b * BORE]), 0, 0.002
                )
            )
    elif form == "tree":
        yield hull(extrude(circle(0.04, 48), -COM, CLEARANCE - COM))
        base = np.column_stack([circle(RADIUS), np.full(64, CLEARANCE - COM)])
        yield hull(np.vstack([base, [0, 0, 0.52 - COM]]))
    elif form in BOXES:
        yield dict(type="box", size=s["size"])
    else:
        for piece in parts(form, tuple(s["size"])):
            yield hull(extrude(piece, -h / 2, h / 2))
