"""Offline measurements. Never imported by policy."""

from archived import archived
import numpy as np, json
from pathlib import Path
import cv2 as cv
from geometry import Q0, rig, wrap, rot
from perception import Vision
from scipy.optimize import linear_sum_assignment


def measure(o, labels, verbose):
    true = labels[:-1]
    goal = labels[-1]
    est = o.goal
    err = None if not est or est.mode != goal["form"] else np.linalg.norm(est.xy - goal["xyz"][:2]) * 1e3
    out = dict(n=len(o.gifts), goal_mm=err, time=o.sec, mode=goal["form"], matches=[])
    if verbose:
        print(
            "goal",
            goal["form"],
            np.round(goal["xyz"][:2], 3),
            (
                "missing"
                if not est
                else (est.mode, est.xy.round(3), round(est.clearance, 3), round(est.canopy, 3))
            ),
            err,
            round(o.sec, 3),
            "s",
            len(o.gifts),
        )
    cost = np.array([[np.linalg.norm(obj.xy - g["xyz"][:2]) for obj in o.gifts] for g in true])
    a, b = linear_sum_assignment(cost)
    for i, j in zip(a, b):
        g = true[i]
        obj = o.gifts[j]
        z = np.array(g["poly"])
        center = np.array(g["xyz"][:2])
        gap = cost[i, j] * 1e3
        if gap > 50:
            continue
        dim = np.ptp((z - center) @ rot(obj.yaw), axis=0)
        d = (obj.size - dim) * 1000
        az = abs(np.rad2deg(wrap(obj.yaw - g["yaw"], np.pi / 2)))
        dh = (obj.height - g["size"][2]) * 1000
        data = dict(
            i=int(i),
            form=g["form"],
            xy=gap,
            dz=dh,
            ds=d.tolist(),
            angle=az,
            kind=obj.kind,
            quality=obj.confidence,
        )
        out["matches"].append(data)
        if verbose:
            print(
                i,
                g["form"],
                obj.kind,
                "xy",
                round(gap, 1),
                "z",
                round(dh, 1),
                "dim",
                np.round(d, 1),
                "angle",
                round(az, 1),
                obj.views,
                round(obj.confidence, 2),
            )
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--model")
    p.add_argument("--skip", default="")
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--start", type=int, default=20000)
    a = p.parse_args()
    vis = Vision(a.model)
    results = []
    for seed in range(a.start, a.start + a.count) if a.count else (0, 1, 6, 7):
        if not a.count:
            its, ims = archived(seed, a.root)
            q = Q0
        else:
            j = json.loads((a.root / f"{seed}-0.json").read_text())
            its = j["items"]
            q = np.array(j["q"])
            ims = {k: cv.imread(str(a.root / f"{seed}-0-{k}.jpg"))[:, :, ::-1] for k in rig(q)}
        for name in a.skip.split(","):
            ims.pop(name, None)
        o = vis.detect(ims, q)
        r = measure(o, its, a.verbose or not a.count)
        results.append(dict(seed=seed, total=len(its) - 1, **r))
    if a.out:
        a.out.write_text(json.dumps(results))
    matches = [m for r in results for m in r["matches"]]
    print(
        "seen", len(matches), "of", sum(r["total"] for r in results), "FP", sum(r["n"] for r in results) - len(matches)
    )
    for name in ("xy", "dz", "ds"):
        print(name, np.percentile(np.abs([m[name] for m in matches]), [50, 90, 99]).round(2))
    for mode in ("ring", "tree"):
        errors = [r["goal_mm"] for r in results if r["goal_mm"] is not None and r["mode"] == mode]
        if errors:
            print(mode, len(errors), np.percentile(errors, [50, 90, 100]).round(2))
