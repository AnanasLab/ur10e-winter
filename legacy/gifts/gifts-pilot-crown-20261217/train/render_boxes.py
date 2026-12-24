"""Render four real camera models. Uses only a private copy of the simulator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import time
import cv2 as cv
import numpy as np
from sorbonne.model import Config, CAMERAS, Q0, objects, last, fk, cameras
from sorbonne.render import Renderer
from sorbonne import paper_uv  # noqa: F401
from random_boxes import objects as sample, label, place
from wrapping import Library
from zbuffer import Mask


def save(folder, seed, j, aux, rgb, masks):
    base = folder / f"{seed}-{j}"
    for k, img in rgb.items():
        path = str(base) + "-" + k
        if not cv.imwrite(path + ".jpg", cv.cvtColor(img, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(path)
        if not cv.imwrite(path + "-mask.png", masks[k], [cv.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(path)
    tmp = base.with_suffix(".part")
    tmp.write_text(json.dumps(aux, default=lambda x: x.tolist()))
    tmp.replace(base.with_suffix(".json"))


def main(a):
    cv.setNumThreads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    library = Library(a.sources, a.out / "atlases", a.split, a.panels)
    ray = a.backend == "rtx"
    quality = "rtx-speed" if ray else a.backend
    cfg = Config(
        engine="isaac" if ray else "mujoco",
        quality=quality,
        hz=125,
        physics_hz=500,
        cameras=CAMERAS,
        background="hybrid",
        led=False,
        camera_profile=True,
    )
    sensor = Renderer(SimpleNamespace(cfg=cfg, quality=quality, led=False))
    # Keep the label context separate from both the shader and RTX workers.
    pool = ThreadPoolExecutor(1)
    buffer = pool.submit(Mask, cfg, sensor.responses).result()
    io = ThreadPoolExecutor(2)
    pending = []
    tic = time.monotonic()
    print("begin", a, flush=True)
    try:
        for num, seed in enumerate(range(a.start, a.start + a.scenes * a.stride, a.stride)):
            if all((a.out / f"{seed}-{j}.json").is_file() for j in range(a.poses)):
                continue
            rng = np.random.default_rng([30239, seed])
            items = sample(seed, library, a.mode, a.count)
            if a.turn_tree and items[-1]["form"] == "tree":
                from sorbonne_control.layout import INV, pose

                x, y, z = (INV @ items[-1]["pose"])[:3, 3]
                # Vary the view of individual branches, without crossing the wall.
                items[-1]["pose"] = pose(x, np.clip(y, -0.054, 0.054), z, rng.uniform(-np.pi, np.pi))
            poses = []
            for j in range(a.poses):
                place(items, seed, j, a.mode)
                poses.append({s["name"]: s["pose"] for s in items})
            specs = objects(cfg, {"objects": items})
            if ray and a.light:
                from dataclasses import replace

                sensor.cfg = replace(cfg, appearance_seed=seed)
            mm = pool.submit(buffer.reset, specs)
            sensor.reset(specs)
            mm.result()
            for j, states in enumerate(poses):
                for s in items:
                    s["pose"] = states[s["name"]]
                q = Q0.copy()
                if j or (a.mode == "varied" and rng.random() < 0.3):
                    q += rng.normal(0, [0.071, 0.040, 0.045, 0.049, 0.032, 0.119])
                pre = int(rng.integers(256)) if j else 255
                links = last(fk(q, pre))
                cams = cameras(links)
                st = {s["name"]: dict(pose=s["pose"]) for s in items}
                result = pool.submit(buffer.render, links, cams, st)
                for _ in range((4 if not j else 2) if ray else 1):
                    _, rgb, _t = sensor.capture(links, cams, st)
                masks = result.result()
                aux = dict(
                    seed=seed,
                    pose=j,
                    q=q,
                    pre=pre,
                    split=a.split,
                    backend=a.backend,
                    mode=a.mode,
                    items=label(items),
                )
                # The render mailboxes can be overwritten by the next capture.
                if len(pending) > 3:
                    pending.pop(0).result()
                pending.append(
                    io.submit(save, a.out, seed, j, aux, {k: x.copy() for k, x in rgb.items()}, masks)
                )
            print(seed, len(items) - 1, a.poses, round(time.monotonic() - tic, 3), flush=True)
        for f in pending:
            f.result()
        print("complete", a.scenes * a.poses, round(time.monotonic() - tic, 3), flush=True)
    finally:
        io.shutdown()
        pool.submit(buffer.close).result()
        pool.shutdown()
        sensor.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--scenes", type=int, default=16)
    p.add_argument("--poses", type=int, default=1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--turn-tree", action="store_true")
    p.add_argument("--panels", type=int, default=0)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--light", action="store_true")
    p.add_argument(
        "--split",
        choices=["train", "dev", "test", "novel", "ambient", "print", "blank", "plain"],
        required=True,
    )
    p.add_argument("--mode", choices=["boxes", "varied", "transfer", "extrapolate"], default="boxes")
    p.add_argument("--backend", choices=["rtx", "fast", "soft"], default="rtx")
    main(p.parse_args())
