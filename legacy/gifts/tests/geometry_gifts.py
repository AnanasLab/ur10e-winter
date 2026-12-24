"""Independent checks with GEOS. No robot or solver is needed."""

import sys, json
import numpy as np
import shapely as sh
from sorbonne_control.layout import generate, INV, FAR_WALL, FLOOR, target_center
from sorbonne.festive import outline


def samples(n):
    stats = {}
    bounds = sh.box(*FLOOR)
    for mode in ("tree", "ring"):
        xys = []
        gaps = []
        m = []
        rho = []
        areas = []
        pairs = []
        edges = []
        for seed in range(n):
            ss = generate(mode, seed)
            center = (INV @ ss[-1]["pose"])[:2, 3]
            assert np.allclose(target_center(mode, seed), center)
            xys.append(center)
            if mode == "tree":
                assert (
                    abs(center[0]) <= 0.10000001
                    and 0 <= center[1] - 0.2 - FAR_WALL <= 0.05000001
                )
            else:
                assert np.all(center - 0.2 > FLOOR[:2]) and np.all(
                    center + 0.2 < FLOOR[2:]
                )
            body = []
            for a in ss[:-1]:
                f = INV @ a["pose"]
                contour = outline(a["form"], tuple(a["size"])) @ f[:2, :2].T + f[:2, 3]
                p = sh.Polygon(contour)
                assert p.is_valid and bounds.contains(p)
                x, y, h = a["size"]
                assert min(x, y) <= 0.120 and h < 0.12
                assert max(x, y) <= 0.19
                if a["form"] == "round":
                    assert x == y and 0.10 <= x <= 0.12
                if a["form"] == "heart":
                    assert 0.10 <= x <= 0.12 and 0.08 <= y <= x
                edges.append(p.distance(bounds.boundary))
                gap = p.distance(sh.Point(center)) - 0.2
                if a["form"] == "round":
                    gap = np.linalg.norm(f[:2, 3] - center) - 0.2 - a["size"][0] / 2
                assert gap >= 0.00049999, (mode, seed, gap)
                gaps.append(gap)
                for other in body:
                    assert other.disjoint(p)
                    pairs.append(other.distance(p))
                body.append(p)
                m.append(a["mass"] * 1000)
                rho.append(a["density"])
            areas.append(sum(item.area for item in body) / (np.pi * 0.20**2))
        stats[mode] = dict(
            one_layer_fraction_mean=float(np.mean(areas)),
            one_layer_fraction_p05_p95=np.percentile(areas, [5, 95]).tolist(),
            layouts=n,
            gifts=len(gaps),
            min_gap_mm=min(gaps) * 1000,
            tightest_pair_mm=min(pairs) * 1000,
            closest_wall_mm=min(edges) * 1000,
            min_xy_mm=(np.min(xys, 0) * 1000).tolist(),
            max_xy_mm=(np.max(xys, 0) * 1000).tolist(),
            density_kg_m3=[min(rho), max(rho)],
            mass_g=[min(m), max(m)],
        )
    print(json.dumps(stats))


if __name__ == "__main__":
    samples(int(sys.argv[1]))
