"""Build per-instance masks, exclusively offline. No scene data linked to runtime."""

from pathlib import Path
import sys, time, json, argparse
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import rig, circles

cv.setNumThreads(1)


def labels(project, items):
    w, h = project.wh
    m = np.zeros((h, w), np.uint8)
    # Far-to-near visibility. Bits distinguish sides, tops and instance IDs.
    centers = []
    for i, s in sorted(
        enumerate(items, 1), key=lambda a: -np.linalg.norm(project.eye - np.array(a[1]["xyz"]))
    ):

        def uv(x, z):
            return np.rint(project.project(x, z) * 16).astype(np.int32)

        if s["form"] == "ring":
            continue
        if "triangles" in s:
            pts = project.pixels(np.array(s["triangles"]).reshape(-1, 3))
            for triangle in np.rint(pts * 16).astype(np.int32).reshape(-1, 3, 2):
                cv.fillConvexPoly(m, triangle, 100, shift=4)
            continue
        if s["form"] == "tree":
            # This is only annotation of the training mesh, not an inference model.
            c = np.array(s["xyz"])[:2]
            crown = uv(circles(c, 0.2), 0.12)
            pts = np.vstack([crown, uv([c], 0.52)])
            cv.fillConvexPoly(m, cv.convexHull(pts), 100, shift=4)
            stem = circles(c, 0.04)
            cv.fillConvexPoly(m, cv.convexHull(np.vstack([uv(stem, 0), uv(stem, 0.12)])), 100, shift=4)
            centers.append(np.mean(crown, axis=0) / 16)
            continue
        p = np.array(s["poly"])
        height = s["size"][2]
        a, b = uv(p, 0), uv(p, height)
        cv.fillPoly(m, [a], i + 30, shift=4)
        for j in range(len(p)):
            cv.fillConvexPoly(m, np.array([a[j - 1], a[j], b[j], b[j - 1]]), i + 30, shift=4)
        cv.fillPoly(m, [b], i, shift=4)
        centers.append(b.mean(0) / 16)
    return m, centers


def convert(p):
    q = json.loads(p.read_text())
    for k, c in rig(q["q"]).items():
        m, _ = labels(c, q["items"])
        out = p.with_name(p.stem + "-" + k + "-mask.png")
        cv.imwrite(str(out.with_suffix(".part.png")), m, [cv.IMWRITE_PNG_COMPRESSION, 2])
        out.with_suffix(".part.png").replace(out)
    return p.name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--follow", type=int, default=0)
    a = ap.parse_args()
    from multiprocessing import Pool

    with Pool(4) as pool:
        deadline = time.time() + a.follow
        while True:
            paths = sorted(
                p for p in a.root.glob("*.json") if not p.with_name(p.stem + "-wrist-mask.png").exists()
            )
            if paths:
                result = pool.map(convert, paths, chunksize=4)
                print(len(result), result[-1], flush=True)
            if time.time() > deadline:
                break
            time.sleep(5)
