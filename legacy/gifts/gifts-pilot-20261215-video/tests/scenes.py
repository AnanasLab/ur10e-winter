"""Portable observation cache for planner regressions, with no simulator state."""

import json, argparse, dataclasses
from pathlib import Path
from archived import archived
import cv2 as cv
import numpy as np
from geometry import Q0, rig
from perception import Vision, Observation, Gift, Goal
from perception_eval import measure


def encode(o):
    return json.dumps(dataclasses.asdict(o), default=lambda a: a.tolist(), separators=(",", ":"))


def load(path):
    data = json.loads(path.read_text())
    g = data["goal"]
    if g:
        for k in ("xy", "rim", "profile"):
            if g[k] is not None:
                g[k] = np.array(g[k])
        g = Goal(**g)
    obj = []
    for item in data["gifts"]:
        for k in ("xy", "poly", "size"):
            item[k] = np.array(item[k])
        obj.append(Gift(**item))
    return Observation(obj, g, data["sec"], tuple(data["names"]))


def read(root, s):
    if not (root / f"{s}-0.json").exists():
        it, im = archived(s, root)
        return it, im, Q0
    j = json.loads((root / f"{s}-0.json").read_text())
    q = np.array(j["q"])
    im = {k: cv.imread(str(root / f"{s}-0-{k}.jpg"))[:, :, ::-1] for k in rig(q)}
    return j["items"], im, q


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model")
    p.add_argument("--cache", action="store_true")
    p.add_argument("--skip", default="")
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--start", type=int, default=31000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vis = Vision(a.model)
    results = []
    for s in range(a.start, a.start + a.count) if a.count else (0, 1, 6, 7):
        its, ims, q = read(a.root, s)
        for k in a.skip.split(","):
            ims.pop(k, None)
        debug = {} if a.cache else None
        o = vis.detect(ims, q, debug=debug)
        if a.cache and its[-1]["form"] == "tree":
            truth = its[-1]
            fields = dict(xy=truth["xyz"][:2], q=q)
            if "triangles" in truth:
                points = np.array(truth["triangles"]).reshape(-1, 3)
                delta = points[:, :2] - fields["xy"]
                external = points[np.linalg.norm(delta, axis=1) > 0.11]
                fields["bottom"] = external[:, 2].min()
                fields["outer"] = np.linalg.norm(delta, axis=1).max()
            else:
                fields.update(bottom=0.12, outer=0.2)
            for k, m in debug["maps"].items():
                fields[k] = cv.imencode(".png", np.uint8(np.clip(255 * m[3], 0, 255)))[1]
            np.savez(a.out / f"{s}.npz", **fields)
        (a.out / f"{s}.json").write_text(encode(o))
        r = measure(o, its, False)
        results.append(dict(seed=s, **r))
        print(s, r["n"], r["mode"], r["goal_mm"], round(o.sec, 2), flush=True)
    (a.out / "metrics.json").write_text(json.dumps(results))
