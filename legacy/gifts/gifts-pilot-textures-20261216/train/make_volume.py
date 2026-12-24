"""Offline only. Project precomputed segmenter scores and attach separate targets."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys, time
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrated import calibrated
from geometry import box, wrap
from box_volume import Lift, VIEWS

lift = Lift()
cv.setNumThreads(1)


def annotate(meta):
    truth = []
    for g in meta["items"][:-1]:
        x, y, z = g["xyz"]
        l, w, h = g["size"]
        a = g["yaw"]
        rect = g["form"] in ("box", "window", "fold")
        if rect:
            if w > l:
                a += np.pi / 2
                l, w = w, l
        else:
            _, (l, w), a = box(np.array(g["poly"]))
        truth.append([x, y, l, w, h, wrap(a), int(rect)])
    return truth


def work(args):
    p, dest = args
    meta = json.loads(p.read_text())
    out = dest / p.name
    maps = {k: cv.imread(str(p.with_name(p.stem + "-" + k + ".png"))) for k in VIEWS}
    vol = lift(calibrated(meta), maps, cached=True)
    path = out.with_suffix(".bin")
    tmp = path.with_suffix(".buf")
    vol.tofile(tmp)
    tmp.replace(path)
    f = out.with_suffix(".part")
    f.write_text(json.dumps(annotate(meta)))
    f.replace(out)
    return p.stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--take", type=int)
    a = ap.parse_args()
    paths = []
    for folder in sorted(a.source.iterdir()):
        if not folder.is_dir():
            continue
        dest = a.out / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        paths.extend(
            (p, dest) for p in sorted(folder.glob("*-*.json"))[: a.take] if not (dest / p.name).exists()
        )
    begin = time.monotonic()
    print("Input frames", len(paths), flush=True)
    with mp.Pool(a.workers) as pool:
        for i, item in enumerate(pool.imap_unordered(work, paths, chunksize=3), 1):
            if i % 100 == 0 or i == len(paths):
                print(i, item, round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    main()
