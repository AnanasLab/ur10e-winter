"""Run the trained RGB model on unlabelled photos. Save only neural predictions and a sidecar.
The label sidecar is read for training targets in a separate process.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time
import cv2 as cv
import numpy as np
import torch
from fit import Segment

KEYS = ("left", "right", "shoulder_down", "wrist")


class Frames:
    def __init__(self, paths, jitter):
        self.paths = paths
        self.jitter = jitter

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        views = []
        seed, pose = map(int, path.stem.split("-"))
        r = np.random.default_rng([48761, seed, pose])
        for name in KEYS:
            img = cv.imread(str(path.with_name(path.stem + "-" + name + ".jpg")))
            h, w = img.shape[:2]
            scale = 0.78 if name == "shoulder_down" else 0.88
            img = cv.resize(img, (int(round(w * scale / 16)) * 16, int(round(h * scale / 16)) * 16))
            if self.jitter and r.random() < self.jitter:
                gain = r.uniform(0.85, 1.16, 3) * r.uniform(0.72, 1.23)
                lut = np.uint8(
                    np.clip((np.arange(256)[:, None] / 255) ** r.uniform(0.72, 1.4) * gain * 255, 0, 255)
                )[None]
                img = cv.LUT(img, lut)
                if r.random() < 0.5:
                    img = cv.GaussianBlur(img, (5, 5), r.uniform(0.38, 1.34))
            views.append(img)
        return idx, views


def store(path, imgs, dest):
    if len(imgs) != 4:
        raise ValueError(path)
    for name, img in zip(KEYS, imgs):
        out = dest / (path.stem + "-" + name + ".png")
        ok = cv.imwrite(str(out), img, [cv.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(out)
    tmp = dest / (path.stem + ".part")
    tmp.write_bytes(path.read_bytes())
    tmp.replace(dest / path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tree-only", action="store_true")
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--take", type=int)
    ap.add_argument("--jitter", type=float, default=0.12)
    args = ap.parse_args()
    print(args)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    net = Segment().eval()
    net.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True)["state"])
    net.to(device="cuda", memory_format=torch.channels_last)
    args.root.mkdir(parents=True, exist_ok=True)
    params = json.dumps(
        {"sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(), "jitter": args.jitter}
    )
    if args.tree_only:
        params = json.dumps(dict(json.loads(params), tree_only=True))
    meta = args.root / "model.json"
    if meta.exists() and meta.read_text() != params:
        raise ValueError("Use a new cache name with new weights")
    meta.write_text(params)
    todo = []
    for d in args.folders:
        dest = args.root / d.name
        dest.mkdir(exist_ok=True)
        frames = sorted(d.glob("*-*.json"))[: args.take]
        todo.extend(p for p in frames if not (dest / p.name).exists())
        print(d, len(frames), len(todo), flush=True)
    ds = Frames(todo, args.jitter)
    data = torch.utils.data.DataLoader(
        ds, num_workers=args.workers, batch_size=args.batch, pin_memory=True, prefetch_factor=2
    )
    saved = []
    start = time.monotonic()
    done = 0
    with torch.inference_mode(), ThreadPoolExecutor(args.workers) as pool:
        for idx, views in data:
            packs = []
            for view in views:
                x = (view.cuda(non_blocking=True).float() / 127.5 - 1.0).permute(0, 3, 1, 2)
                with torch.autocast("cuda", dtype=torch.float16):
                    y = net(x)
                maps = (
                    (y[:, [3] if args.tree_only else [0, 2, 4]].float().sigmoid() * 255)
                    .round()
                    .to(torch.uint8)
                )
                packs.append(maps.permute(0, 2, 3, 1).contiguous().cpu().numpy())
            for k, imgs in zip(idx.tolist(), zip(*packs)):
                p = todo[k]
                saved.append(pool.submit(store, p, imgs, args.root / p.parent.name))
                done += 1
                if len(saved) > args.workers * 3:
                    saved.pop(0).result()
                if done % 100 == 0 or done == 4:
                    print(done, len(todo), round(time.monotonic() - start, 2), flush=True)
        for f in saved:
            f.result()
    print("cached", len(todo), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
