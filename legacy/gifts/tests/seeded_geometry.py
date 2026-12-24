"""Independent planar checks against GEOS, not used to select or reject layouts."""

import json, sys, hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import shapely as sh
from sorbonne_control.runner import encode
from sorbonne_control.gifts import Gifts
from sorbonne_control.layout import FLOOR, FAR_WALL, INV, CATALOG, target_center, MARGIN
from sorbonne.festive import outline, parts, volume


def check(n):
    walls = sh.box(*FLOOR)
    stats = Counter()
    counts = Counter()
    mins = np.full(3, np.inf)
    masses = []
    fills = []
    digest = hashlib.sha256()
    for seed in range(n):
        t = Gifts(seed=seed)
        expected = "tree" if seed % 2 else "ring"
        assert t.mode == expected and len(set(t.catalog)) == len(t.names) == 7
        assert t.props()[-1]["form"] == expected
        first = encode(t.props())
        assert first == encode(Gifts(seed=seed).props())
        digest.update(first.encode())
        counts[expected] += 1
        stats.update(t.catalog)
        xy = (INV @ t.props()[-1]["pose"])[:2, 3]
        assert np.allclose(xy, target_center(expected, seed))
        if expected == "tree":
            assert abs(xy[0]) <= 0.1 and 0 <= xy[1] - 0.2 - FAR_WALL <= 0.05
        else:
            assert np.all(xy - 0.2 >= FLOOR[:2] + 0.01 - 1e-12) and np.all(
                xy + 0.2 <= FLOOR[2:] - 0.01 + 1e-12
            )
        body = []
        for s in t.props()[:-1]:
            form, size = s["form"], tuple(s["size"])
            assert min(size[:2]) <= 0.12001 and max(size) <= 0.19 and size[2] < 0.12
            p = outline(form, size)
            g = sh.Polygon(p)
            assert g.is_valid and g.centroid.distance(sh.Point(0, 0)) < 1e-8
            assert np.max(abs(np.ptp(p, 0) - size[:2])) < 1e-8
            pieces = [sh.Polygon(q) for q in parts(form, size)]
            assert all(
                q.is_valid and abs(q.convex_hull.area - q.area) < 1e-12 for q in pieces
            )
            assert abs(sum(q.area for q in pieces) - g.area) < 1e-12
            assert sh.union_all(pieces).symmetric_difference(g).area < 1e-12
            assert abs(s["mass"] - s["density"] * g.area * size[2]) < 1e-10
            masses.append(s["mass"])
            v = INV @ s["pose"]
            assert abs(v[2, 3] - size[2] / 2 - 0.00025) < 1e-7
            a = sh.Polygon(p @ v[:2, :2].T + v[:2, 3])
            assert walls.contains(a)
            gap = a.distance(sh.Point(xy)) - 0.2
            if form == "round":
                gap = np.linalg.norm(xy - v[:2, 3]) - 0.2 - size[0] / 2
            sep = min([a.distance(b) for b in body] or [np.inf])
            mins = np.minimum(mins, [a.distance(walls.boundary), gap, sep])
            assert min(mins) > MARGIN - 1e-8, (seed, mins)
            body.append(a)
        fills.append(sum(g.area for g in body) / (0.04 * np.pi))
    assert set(stats) == set(CATALOG)
    print(
        json.dumps(
            dict(
                seeds=n,
                goals=counts,
                catalog=stats,
                gifts=sum(stats.values()),
                min_mm=dict(zip(("wall", "goal", "other"), np.round(1000 * mins, 5))),
                mean_single_layer=float(np.mean(fills)),
                mass_g=[1000 * min(masses), 1000 * max(masses)],
                sha256=digest.hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    check(int(sys.argv[1]))
