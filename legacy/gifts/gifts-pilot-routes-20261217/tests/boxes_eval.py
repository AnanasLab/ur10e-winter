"""Paired RGB evaluation. Never imported by the runtime or a training dataset."""

from pathlib import Path
import argparse
import json
import sys
import time
import multiprocessing as mp

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from footprint import overlap as iou

RECT = {"box", "fold", "window"}
VIEWS = ("left", "right", "shoulder_down", "wrist")


def polygon(p):
    return cv.convexHull(np.array(p, np.float32))


def angular(d, period):
    return abs((d + 0.5 * period) % period - 0.5 * period)


def match(o, items):
    true = items[:-1]
    boxes = o.gifts
    tc = np.array([g["xyz"][:2] for g in true]).reshape(-1, 2)
    pc = np.array([g.xy for g in boxes]).reshape(-1, 2)
    d = np.linalg.norm(tc[:, None, :] - pc[None, :, :], axis=2) * 1000
    overlap = np.zeros_like(d)
    gt = [polygon(g["poly"]) for g in true]
    pr = [polygon(g.poly) for g in boxes]
    for i, j in zip(*np.where(d < 80)):
        overlap[i, j] = iou(gt[i], pr[j])
    # Preserve a good match in a crowded scene when one element is missing.
    possible = (d < 30) & (overlap > 0.10)
    a, b = linear_sum_assignment(np.where(possible, 1 - overlap + d / 100, 1e4))
    lookup = {i: j for i, j in zip(a, b) if possible[i, j]}
    result = []
    for i, g in enumerate(true):
        j = lookup.get(i)
        l, w, h = np.array(g["size"]) * 1e3
        yaw = g["yaw"]
        if l < w:
            l, w, yaw = w, l, yaw + np.pi / 2
        row = dict(
            i=i,
            form=g["form"],
            material=g.get("material"),
            texture=g.get("texture"),
            true_xy=(tc[i] * 1000).tolist(),
            l=l,
            w=w,
            h=h,
            yaw=float(yaw),
            visible=j is not None,
            det=False,
            good=False,
            kind=None,
        )
        if j is not None:
            obj = boxes[j]
            size = obj.size * 1000
            angle = obj.yaw
            if size[0] < size[1]:
                size = size[::-1]
                angle += np.pi / 2
            deg = float(np.rad2deg(angular(angle - yaw, np.pi / 2 if l - w <= max(2, 0.03 * l) else np.pi)))
            signed = np.array([size[0] - l, size[1] - w, obj.height * 1000 - h])
            det = bool(overlap[i, j] >= 0.5)
            good = bool(
                det
                and obj.kind == "box"
                and d[i, j] <= 5.0
                and deg <= 5.0
                and np.max(abs(signed[:2])) <= 6.0
                and abs(signed[2]) <= 5.0
            )
            row.update(
                pred=int(j),
                det=det,
                good=good,
                kind=obj.kind,
                xy=float(d[i, j]),
                iou=float(overlap[i, j]),
                ds=signed[:2].tolist(),
                dz=float(signed[2]),
                angle=deg,
                axis_deg=float(np.rad2deg(angular(angle - yaw, np.pi / 2))),
                conf=float(obj.confidence),
                views=int(obj.views),
                fitted=len(getattr(obj, "edge_views", ())),
            )
        result.append(row)
    goal = items[-1]
    err = (
        float(np.linalg.norm(o.goal.xy - goal["xyz"][:2]) * 1e3)
        if o.goal and o.goal.mode == goal["form"]
        else None
    )
    return dict(
        records=result,
        n_pred=len(boxes),
        goal_mm=err,
        mode=goal["form"],
        sec=round(o.sec, 5),
        pred=[
            dict(
                xy=g.xy.tolist(),
                angle=float(g.yaw),
                dim=g.size.tolist(),
                z=float(g.height),
                kind=g.kind,
                poly=g.poly.tolist(),
            )
            for g in boxes
        ],
    )


def segmentation(info, base):
    counts = np.zeros((5, 3), dtype=np.int64)
    for k, maps in info["maps"].items():
        path = base.with_name(base.stem + "-" + k + "-mask.png")
        if not path.exists():
            continue
        m = cv.imread(str(path), 0)
        top = (m > 0) & (m < 25)
        ids = m * top
        core = (cv.erode(ids, np.ones((7, 7), "u1")) == cv.dilate(ids, np.ones((7, 7), "u1"))) & top
        y = (top, core, (m > 30) & (m < 55), m == 100, cv.erode(ids, None) != cv.dilate(ids, None))
        for j, t in enumerate(y):
            p = maps[j] > 0.5
            counts[j] += [np.count_nonzero(p & t), np.count_nonzero(p), np.count_nonzero(t)]
    return counts.tolist()


def metrics(results):
    rows = [row for z in results for row in z["records"]]
    total = len(rows)
    correct = sum(z["det"] for z in rows)
    agree = [z for z in rows if z["form"] in RECT]
    hit = [z for z in agree if z["visible"]]
    est = sum(r["n_pred"] for r in results)
    out = dict(
        scenes=len(results),
        n=total,
        est=est,
        match=sum(z["visible"] for z in rows),
        tp=correct,
        fp=est - correct,
        fn=total - correct,
        precision=round(correct / max(est, 1), 5),
        recall=round(correct / max(total, 1), 5),
        boxes=len(agree),
        good=sum(z["good"] for z in agree),
        goodRate=round(sum(z["good"] for z in agree) / max(1, len(agree)), 5),
        goals=sum(z["goal_mm"] is not None and z["goal_mm"] < 15 for z in results),
    )
    if results and "counts" in results[0]:
        tp, p, t = np.sum([z["counts"] for z in results], axis=0).T
        out["iou"] = (tp / np.maximum(1, p + t - tp)).round(5).tolist()

    def q(seq):
        return np.percentile(np.abs(seq), [50, 90, 95, 99]).round(3).tolist() if len(seq) else []

    if hit:
        for k in ["xy", "dz", "angle", "axis_deg"]:
            out[k] = q([z[k] for z in hit])
        ds = np.array([z["ds"] for z in hit])
        out["length"] = q(ds[:, 0])
        out["width"] = q(ds[:, 1])
        out["max_dim"] = q(abs(ds).max(1))
        out["bias"] = np.median([[*z["ds"], z["dz"]] for z in hit], axis=0).round(2).tolist()
    out["sec"] = q([z["sec"] for z in results])
    return out


def init(a):
    global vis, still, opt
    sys.path.insert(0, str(a.code.resolve()))
    from perception import Vision
    from stand.edges import still

    vis = Vision(a.seg, threads=a.threads)
    opt = a
    sys.path.append(str(Path(__file__).resolve().parents[1] / "train"))
    if a.heads:
        from box_pipeline import Boxes

        vis.boxes = Boxes(a.heads)
    if a.no_pose:
        vis.boxes = None


def read(base, skip=(), noise=0):
    meta = json.loads(base.read_text())
    rgb = {}
    r = np.random.default_rng(int(base.name.split("-")[0]) + 5525)
    for k in VIEWS:
        if k in skip:
            continue
        f = base.with_name(base.stem + "-" + k + ".jpg")
        if not f.exists():
            continue
        x = cv.cvtColor(cv.imread(str(f)), cv.COLOR_BGR2RGB)
        if noise:
            shift = r.normal(0, noise, (2,))
            x = cv.warpAffine(x, np.c_[np.eye(2), shift], x.shape[1::-1], borderMode=cv.BORDER_REFLECT_101)
            gamma = r.uniform(0.72, 1.47)
            x = cv.LUT(
                x, np.uint8(np.clip((np.arange(256) / 255) ** gamma * r.uniform(0.72, 1.15) * 255, 0, 255))
            )
            x = cv.GaussianBlur(x, (5, 5), r.uniform(0.33, 1.26))
            x = np.uint8(np.clip(x + r.normal(0, r.uniform(1, 6), x.shape).astype(np.float32), 0, 255))
        rgb[k] = x
    return rgb, meta


def run(base):
    imgs, meta = read(base, opt.skip.split(","), opt.noise)
    info = {}
    from contextlib import nullcontext
    from unittest.mock import patch
    import perception

    q = np.array(meta["q"])
    context = nullcontext()
    if "cameras" in meta:
        from calibrated import calibrated

        context = patch.object(perception, "rig", return_value=calibrated(meta))
    with context:
        if opt.still:
            obs = still(vis, imgs, q, debug=info)
        else:
            obs = vis.detect(imgs, q, debug=info)
    res = match(obs, meta["items"])
    if opt.masks:
        res["counts"] = segmentation(info, base)
    res["scene"] = base.parent.name + "/" + base.stem
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--code", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--seg", type=Path)
    p.add_argument("--heads", type=Path)
    p.add_argument("--no-pose", action="store_true")
    p.add_argument("--masks", action="store_true")
    p.add_argument("--still", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--skip", default="")
    p.add_argument("--noise", type=float, default=0)
    p.add_argument("--take", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for d in a.data:
        b = sorted(d.glob("*-*.json"))[a.offset :]
        paths.extend(b[: a.take] if a.take else b)
    if not paths:
        raise FileNotFoundError(a.data)
    print(a, len(paths), flush=True)
    t = time.monotonic()
    rows = []
    with (
        mp.get_context("spawn").Pool(a.workers, init, (a,)) as pool,
        a.out.with_suffix(".tmp").open("w") as f,
    ):
        for row in pool.imap(run, paths, chunksize=2):
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 50 == 0:
                f.flush()
                print("scenes", len(rows), round(time.monotonic() - t, 2), flush=True)
    a.out.with_suffix(".tmp").replace(a.out)
    print(json.dumps(metrics(rows), ensure_ascii=False))


if __name__ == "__main__":
    main()
