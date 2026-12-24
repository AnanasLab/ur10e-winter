"""Measure neural proposals and edge refinement before tracker integration."""

from pathlib import Path
from types import SimpleNamespace
import json, argparse, sys, time
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.calibrated import calibrated
from box_detector import Detector
from box_pose import Pose, vector
from boxes_eval import metrics, match, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("detector", type=Path)
    p.add_argument("edges", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--take", type=int)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--skip", default="")
    p.add_argument("--threshold", type=float, default=0.36)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    print(a, flush=True)
    a.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(a.threads)
    model = Detector(a.detector)
    pose = Pose(a.edges)
    for d in a.datasets:
        path = a.cache / d.name
        output = a.out / (d.name + ".jsonl")
        samples = []
        refs = []
        with output.open("w") as f:
            for file in sorted(path.glob("*-*.json"))[: a.take]:
                images, meta = read(d / file.name, a.skip.split(","))
                cams = {k: v for k, v in calibrated(meta).items() if k in images}
                maps = {k: cv.imread(str(path / (file.stem + "-" + k + ".png"))) for k in images}
                start = time.monotonic()
                cand = model.candidates(cams, maps, a.threshold, cached=True)
                objs = [z.as_gift(len(cams)) for z in cand]
                det_time = time.monotonic() - start
                fits = pose.refine([vector(g) for g in objs], cams, images, maps, a.steps, cached=True)
                final = [z.gift(g) for z, g in zip(fits, objs)]
                dt = time.monotonic() - start
                ref = match(SimpleNamespace(gifts=objs, goal=None, sec=det_time), meta["items"])
                data = match(SimpleNamespace(gifts=final, goal=None, sec=dt), meta["items"])
                data.update(
                    scene=d.name + "/" + file.stem,
                    ref=ref,
                    quality=[
                        dict(
                            score=c.score,
                            rect=c.rectangular,
                            align=c.alignment,
                            strength=z.strength,
                            weak=z.weak,
                            views=z.per_view.tolist(),
                            err=z.error,
                        )
                        for c, z in zip(cand, fits)
                    ],
                )
                refs.append(ref)
                samples.append(data)
                f.write(json.dumps(data) + "\n")
        for table in (refs, samples):
            m = metrics(table)
            print(
                d.name,
                m["n"],
                m["tp"],
                m["fp"],
                m["boxes"],
                m["good"],
                *[m.get(k, [])[::2] for k in ("xy", "dz", "max_dim", "angle", "sec")],
                flush=True,
            )


if __name__ == "__main__":
    main()
