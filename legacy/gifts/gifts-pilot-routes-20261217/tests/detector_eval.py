"""Test detector peaks without help from geometric proposals, on cached RGB logits."""

import json, argparse
from pathlib import Path
import sys, time
from types import SimpleNamespace
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.calibrated import calibrated
from box_detector import Detector
from box_volume import VIEWS
from boxes_eval import match, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("data", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--take", type=int)
    p.add_argument("--skip", default="")
    a = p.parse_args()
    cv.setNumThreads(3)
    det = Detector(a.model)
    for folder in a.data:
        tables = {t: [] for t in (0.18, 0.26, 0.32, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.72, 0.8)}
        raw = []
        for f in sorted(folder.glob("*-*.json"))[: a.take]:
            scene = json.loads(f.read_text())
            cams = calibrated(scene)
            maps = {
                k: cv.imread(str(f.with_name(f.stem + "-" + k + ".png")))
                for k in VIEWS
                if k not in a.skip.split(",")
            }
            st = time.monotonic()
            preds = det.candidates(cams, maps, 0.13, cached=True)
            elapsed = time.monotonic() - st
            record = dict(
                scene=f.stem,
                peaks=[
                    dict(
                        xy=z.xy.tolist(),
                        size=z.size.tolist(),
                        yaw=z.yaw,
                        z=z.height,
                        score=z.score,
                        rect=z.rectangular,
                        align=z.alignment,
                    )
                    for z in preds
                ],
            )
            raw.append(record)
            for threshold, out in tables.items():
                o = SimpleNamespace(
                    gifts=[c.as_gift(len(maps)) for c in preds if c.score >= threshold],
                    goal=None,
                    sec=elapsed,
                )
                out.append(match(o, scene["items"]))
        print(
            folder.name,
            "threshold, true, predictions, true positives, false positives, accurate, p50 and p95 errors",
        )
        for threshold, rows in tables.items():
            m = metrics(rows)
            print(
                threshold,
                m["n"],
                m["est"],
                m["tp"],
                m["fp"],
                m["good"],
                *[m.get(k, [])[::2] for k in ("xy", "dz", "max_dim", "angle", "sec")],
                flush=True,
            )
        if a.out:
            a.out.mkdir(exist_ok=True, parents=True)
            (a.out / (folder.name + ".json")).write_text(json.dumps(raw))


if __name__ == "__main__":
    main()
