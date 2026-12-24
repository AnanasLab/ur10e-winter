"""Combine calibrated neural boxes with multiview silhouettes for irregular gifts."""

from dataclasses import replace
import cv2 as cv
import numpy as np
from geometry import bounds, box, wrap
from box_detector import Detector
from box_pose import Pose, vector


def intersection(a, b):
    # Work in millimetres. Float32 polygon tolerances are absolute in OpenCV.
    ha = cv.convexHull((a.poly * 1000).astype("f"))
    hb = cv.convexHull((b.poly * 1000).astype("f"))
    shared = cv.intersectConvexConvex(ha, hb)[0]
    return min(1.0, shared / max(1.0, min(cv.contourArea(ha), cv.contourArea(hb))))


def duplicate(a, b):
    d = np.linalg.norm(a.xy - b.xy)
    if d < 0.35 * (min(a.size) + min(b.size)):
        return True
    if d > 0.52 * (np.linalg.norm(a.size) + np.linalg.norm(b.size)):
        return False
    return abs(a.height - b.height) < 0.024 and intersection(a, b) > 0.5


def strong(fit):
    return 0.72 * fit.strength + 0.28 * fit.weak - 0.06 * min(fit.error, 2.0)


class Boxes:
    def __init__(self, folder):
        self.detector = Detector(folder / "detector.onnx")
        self.pose = Pose(folder / "edges.onnx")

    def measure(self, previous, images, maps, cams, trace=None):
        if len(maps) < 2:
            return previous
        cams = {k: v for k, v in cams.items() if k in maps}
        candidates = self.detector.candidates(cams, maps, 0.32)
        if trace is not None:
            trace["centers"] = candidates
        if not candidates:
            return previous
        starts = []
        owners = []
        for j, p in enumerate(candidates):
            if p.rectangular < 0.30:
                continue
            g = p.as_gift(len(cams))
            starts.append(vector(g))
            owners.append(j)
            # The projected contour is an independent angle estimate for square
            # lids, narrow packages and heavily occluded edges.
            if previous:
                nearest = min(previous, key=lambda z: np.linalg.norm(z.xy - p.xy))
                delta = np.linalg.norm(nearest.xy - p.xy)
                if delta < 0.37 * min(p.size) + 0.007 and nearest.kind != "round":
                    second = vector(nearest)
                    if nearest.kind != "box":
                        centre, dims, yaw = box(nearest.poly)
                        second = np.array([*centre, *dims, nearest.height, yaw])
                    if (
                        p.alignment < 0.6
                        or abs(wrap(second[5] - p.yaw, np.pi / 2)) > 0.04
                        or abs(second[4] - p.height) > 0.005
                        or delta > 0.004
                        or np.max(abs(second[2:4] - p.size)) > 0.008
                    ):
                        starts.append(second)
                        owners.append(j)
        if not starts:
            return previous
        fits = self.pose.refine(starts, cams, images, maps)
        best = {}
        for j, f in zip(owners, fits):
            if np.any(f.box[:2] < bounds[:2]) or np.any(f.box[:2] > bounds[2:]):
                continue
            if j not in best or strong(f) > strong(best[j]):
                best[j] = f
        accepted = []
        for j, f in sorted(best.items(), key=lambda row: -strong(row[1])):
            p = candidates[j]
            views = tuple(k for k, per in zip(cams, f.per_view) if per.mean() > 0.18)
            if len(views) < 2 or strong(f) < 0.49:
                continue
            obj = f.gift(p.as_gift(len(views)))
            verified = tuple(k for k, per in zip(cams, f.per_view) if (per > 0.50).sum() >= 3)
            obj = replace(
                obj,
                confidence=float(np.clip(0.55 * p.score + 0.45 * f.strength, 0.1, 1.0)),
                edge_views=verified,
            )
            if not any(duplicate(obj, x) for x in accepted):
                accepted.append(obj)
        if trace is not None:
            trace.update(box_fits=best, accepted_boxes=accepted)
        if not accepted:
            return previous
        # Preserve the ordering of the existing track proposals. A single
        # completed lid can account for multiple fragments of a printed patch.
        out = []
        used = set()
        for g in previous:
            match = [i for i, x in enumerate(accepted) if duplicate(g, x)]
            if not match:
                out.append(g)
                continue
            i = min(match, key=lambda k: np.linalg.norm(accepted[k].xy - g.xy))
            if i not in used:
                out.append(accepted[i])
                used.add(i)
        out.extend(g for i, g in enumerate(accepted) if i not in used)
        return out
