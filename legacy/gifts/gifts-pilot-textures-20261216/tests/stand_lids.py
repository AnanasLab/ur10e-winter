"""Independent manual 2D evaluation on archived multi-view stills. No robot connection."""

import argparse, sys, json
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from footprint import overlap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", type=Path)
    p.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seg", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.code.resolve()))
    from station import folder_observation
    from stand.edges import still
    from perception import Vision
    from geometry import rig

    v = Vision(a.seg, threads=3)
    annotations = json.loads(Path(__file__).with_name("stand_lids.json").read_text())
    rows = []
    for k, labels in annotations.items():
        path = next(a.logs.glob(f"20261215-{k}-play-*/view-001"))
        imgs, q, qs = folder_observation(path)
        c = rig(q, qs)["wrist"]
        obs = still(v, imgs, q, qs)
        pred = [(c.project(g.poly, g.height) + 0.5) * [640, 360] / c.wh - 0.5 for g in obs.gifts]
        lids = [np.array(x).reshape(4, 2) for x in labels[:-1]]
        heart = np.array(labels[-1])
        iou = np.array(
            [[overlap(p, cv.convexHull(b.astype("f")).reshape(-1, 2)) for b in pred] for p in lids]
        )
        ii, jj = linear_sum_assignment(-iou - (iou >= 0.5))
        scores = np.zeros(len(lids))
        scores[ii] = iou[ii, jj]
        taken = set(jj[scores[ii] >= 0.5])
        ok = any(np.linalg.norm(poly.mean(0) - heart) < 18 for j, poly in enumerate(pred) if j not in taken)
        ds = [
            float(np.linalg.norm(lids[i].mean(0) - pred[j].mean(0)))
            for i, j in zip(ii, jj)
            if scores[i] >= 0.5
        ]
        row = dict(
            scene=k,
            images=len(imgs),
            boxes=len(lids),
            hits=len(taken),
            heart=ok,
            unassigned=len(pred) - len(taken) - int(ok),
            iou=scores.round(3).tolist(),
            center_px=ds,
            dims_mm=[[round(1000 * float(t), 1) for t in (*g.size, g.height)] for g in obs.gifts],
            mode=obs.goal.mode if obs.goal else None,
        )
        rows.append(row)
        print(k, len(taken), len(pred), ok, scores.round(2), flush=True)
    print({k: sum(x[k] for x in rows) for k in ["boxes", "hits", "unassigned", "heart"]})
    a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
