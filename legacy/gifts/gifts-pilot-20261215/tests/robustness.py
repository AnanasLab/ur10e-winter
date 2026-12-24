"""Test RGB perception under camera loss and independent exposure or alignment drift."""

from scenes import read, measure, Vision
from dataclasses import asdict, replace
from world import World
import argparse, json
from pathlib import Path
import cv2 as cv
import numpy as np


class Cached(Vision):
    cached = None

    def maps(self, imgs):
        if self.cached is None:
            return super().maps(imgs)
        return {k: self.cached[k] for k in imgs}


def altered(image, rng, shifts, light):
    b = image
    if light:
        gain = rng.uniform(0.6, 1.27) * rng.uniform(0.85, 1.15, (1, 3))
        gamma = rng.uniform(0.75, 1.38)
        lut = np.uint8((gain * 255 * (np.arange(256)[:, None] / 255) ** gamma).clip(0, 255))
        b = cv.LUT(b, lut.reshape(-1, 1, 3))
        if rng.random() < 0.4:
            b = cv.GaussianBlur(b, (5, 5), rng.uniform(0.5, 1.3))
        b = cv.add(b, rng.normal(0, 3.5, b.shape).astype("float32"), dtype=cv.CV_8U)
    if shifts:
        t = np.eye(2, 3)
        t[:, 2] = rng.uniform(-shifts, shifts, 2)
        b = cv.warpAffine(b, t, b.shape[1::-1], borderMode=cv.BORDER_REFLECT_101)
    return b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--model")
    p.add_argument("--proposals", action="store_true")
    p.add_argument("--still", action="store_true", help="Use stationary RGB edge verification")
    p.add_argument("--light", action="store_true")
    p.add_argument("--px", type=float, default=0.0)
    p.add_argument("--skip", default="full,wrist,left,right,shoulder_down,fixed")
    args = p.parse_args()
    v = Cached(args.model, threads=2)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "stats.jsonl").open("w") as out:
        for s in range(args.start, args.start + args.count):
            gt, ims, q = read(args.root, s)
            rng = np.random.default_rng(14000 + s)
            ims = {k: altered(im, rng, args.px, args.light) for k, im in ims.items()}
            v.cached = None
            v.cached = v.maps(ims)
            for skip in args.skip.split(","):
                inputs = {
                    k: im
                    for k, im in ims.items()
                    if k != skip and (skip != "fixed" or k in ("left", "right"))
                }
                debug = {} if args.proposals else None
                if args.still:
                    from stand.edges import still

                    o = still(v, inputs, q, debug=debug)
                else:
                    o = v.detect(inputs, q, debug=debug)
                d = dict(seed=s, skip=skip, **measure(o, gt, False))
                # The controller fits at most the known number of presents.
                # Report spurious segments before and after this association.
                world = World()
                world.update(o)
                tracks = measure(replace(o, gifts=world.objects), gt, False)
                d["tracked"] = dict(
                    n=tracks["n"],
                    matches=len(tracks["matches"]),
                    xy=[m["xy"] for m in tracks["matches"]],
                )
                if debug is not None:
                    data = dict(
                        truth=[
                            {key: item[key] for key in ["form", "xyz", "poly", "size", "yaw"]}
                            for item in gt
                        ],
                        props=[[k, asdict(obj)] for k, obj in debug["proposals"]],
                    )
                    with (args.out / "candidates.jsonl").open("a") as f:
                        f.write(
                            json.dumps(
                                dict(seed=s, skip=skip, **data),
                                default=lambda x: np.round(x, 6).tolist(),
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                out.write(json.dumps(d) + "\n")
            print(s, len(d["matches"]), flush=True)
            out.flush()


if __name__ == "__main__":
    main()
