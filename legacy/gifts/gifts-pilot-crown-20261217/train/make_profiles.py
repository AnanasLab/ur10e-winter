"""Extract predicted-mask and RGB edge strips. Truth is used for targets and crop jitter."""

from pathlib import Path
import argparse, json, multiprocessing as mp, sys, time
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from box_pose import profile_targets, get_strips
from box_volume import VIEWS
from calibrated import calibrated

cv.setNumThreads(1)


def jitter(objects, seed, j, draws):
    rng = np.random.default_rng([9021, seed, j])
    truth, indices = [], []
    for i, g in enumerate(objects[:-1], 1):
        if g["form"] in ("box", "window", "fold"):
            truth.append([*g["xyz"][:2], *g["size"], g["yaw"]])
            indices.append(i)
    if not indices:
        return None
    y = np.repeat(truth, draws, axis=0)
    ids = np.repeat(indices, draws)
    n = len(y)
    # Mix small residuals, imperfect detector proposals, large angular errors,
    # poor depth and clipped lids, all sampled in metric coordinates.
    kind = np.arange(n) % draws
    sigma = np.array(
        [
            [0.001, 0.001, 0.0016, 0.0016, 0.001, 0.015],
            [0.0025, 0.0025, 0.005, 0.005, 0.004, 0.064],
            [0.005, 0.005, 0.008, 0.008, 0.007, 0.111],
            [0.003, 0.003, 0.007, 0.007, 0.011, 0.084],
            [0.008, 0.008, 0.017, 0.017, 0.003, 0.042],
            [0.0024, 0.0024, 0.005, 0.005, 0.005, 0.22],
        ]
    )
    kind = np.where(rng.random(n) < 0.45, rng.integers(0, len(sigma), n), kind)
    x = y + rng.normal(size=y.shape) * sigma[kind % len(sigma)]
    x[:, 2:4] = np.clip(x[:, 2:4], 0.011, 0.325)
    x[:, 4] = np.clip(x[:, 4], 0.005, 0.205)
    return x, y, ids


def process(item):
    files, root, dest, draws = item
    samples = []
    targets = []
    for path in files:
        data = json.loads(path.read_text())
        seed, j = map(int, path.stem.split("-"))
        batch = jitter(data["items"], seed, j, draws)
        if batch is None:
            continue
        x, y, ids = batch
        cams = {k: v for k, v in calibrated(data).items() if k in VIEWS}
        rgb, maps, labels = {}, {}, {}
        for k in cams:
            image = str(root / (path.stem + "-" + k))
            rgb[k] = cv.cvtColor(cv.imread(image + ".jpg"), cv.COLOR_BGR2RGB)
            maps[k] = cv.imread(str(path.with_name(path.stem + "-" + k + ".png")))
            labels[k] = cv.imread(image + "-mask.png", 0)
        pixels = get_strips(x, cams, rgb, maps, cached=True).reshape(-1, 16, 48, 6)
        dt = profile_targets(x, y, cams, ids, labels).reshape(-1, 16)
        # Keep both occluded edges and random negative offsets.
        keep = np.any(dt > -100, axis=1) | (np.random.default_rng([seed, j, 884]).random(len(dt)) < 0.53)
        samples.append(pixels[keep])
        targets.append(dt[keep])
    if not samples:
        return None
    a = np.concatenate(samples)
    y = np.concatenate(targets)
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, x=a, y=y)
    tmp.replace(dest)
    return len(a), int((y > -100).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--legacy", type=Path, default=Path("gp_dev"))
    p.add_argument("--data", type=Path)
    p.add_argument("--take", type=int)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--chunk", type=int, default=16)
    a = p.parse_args()
    tasks = []
    for folder in sorted(a.source.iterdir(), reverse=True):
        if not folder.is_dir():
            continue
        root = (a.legacy if folder.name in ("data", "data_plain") else a.data) / folder.name
        out = a.out / folder.name
        out.mkdir(parents=True, exist_ok=True)
        paths = sorted(folder.glob("*-*.json"))[: a.take]
        for i in range(0, len(paths), a.chunk):
            chunk = paths[i : i + a.chunk]
            dst = out / (chunk[0].stem + "_" + chunk[-1].stem + ".npz")
            if not dst.is_file():
                tasks.append((chunk, root, dst, a.draws))
    print("shards", len(tasks), flush=True)
    tic = time.monotonic()
    total = visible = 0
    with mp.Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(process, tasks), 1):
            if res:
                total += res[0]
                visible += res[1]
            if i % 10 == 0 or i == len(tasks):
                print(
                    i,
                    total,
                    round(visible / max(16 * total, 1), 4),
                    round(time.monotonic() - tic, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
