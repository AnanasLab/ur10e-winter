"""Search the remaining floor in the circle with the full open hand.

For each rotation the admissible package centres are the intersection of
translated disks. Subtract the Minkowski differences for the carried object
and the two fingers separately, since the space between them is usable.
The mask only proposes centres. All accepted plans use continuous metric
polygons and the same checks on the robot, the load and the return path.
"""

import time
import cv2 as cv
import numpy as np
from geometry import hull, rect, rot
from packing import Drop, gap_need, source_grips, hand_space, overlap

PITCH = 0.002
MID = 100


def pixel(xy):
    return np.rint(xy / PITCH + MID).astype(np.int32)


def exclude(mask, fixed, moving):
    forbidden = hull((fixed[:, None, :] - moving).reshape(-1, 2))
    cv.fillConvexPoly(mask, pixel(forbidden), 0)


def openings(obj, goal, others, deadline):
    nearby = [(o, hull(o.poly) - goal.xy) for o in others if np.linalg.norm(o.xy - goal.xy) < 0.39]
    grasps = list(source_grips(obj, others, True))[:10]
    if not grasps:
        return []
    pairs = []
    for step in range(60):
        if time.monotonic() >= deadline:
            break
        turn = np.deg2rad(3 * ((step + 1) // 2) * (-1 if step % 2 else 1))
        yaw = obj.yaw + turn
        shape = hull(obj.at(np.zeros(2), yaw))
        region = np.ones((2 * MID + 1, 2 * MID + 1), np.uint8)
        for v in pixel(-shape):
            mask = np.zeros_like(region)
            cv.circle(mask, tuple(v), int((goal.radius - 0.013) / PITCH), 1, -1)
            region &= mask
        for o, poly in nearby:
            exclude(region, poly, shape)
        region = cv.erode(region, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
        if not region.any():
            continue
        for g in grasps:
            free = region.copy()
            angle = g.yaw + turn
            offset = rot(turn) @ g.offset
            for o, poly in nearby:
                total = gap_need(o.support + o.height, g.extra) + 0.003
                for sign in (-1, 1):
                    pad = (
                        rect([sign * (g.width + total) / 2, 0], [total + 0.005, 0.039], 0) @ rot(angle).T
                        + offset
                    )
                    exclude(free, poly, pad)
            if not free.any():
                continue
            _, radius, _, xy = cv.minMaxLoc(cv.distanceTransform(free, cv.DIST_L2, 3))
            p = goal.xy + PITCH * (np.array(xy) - MID)
            if np.linalg.norm(p + shape - goal.xy, axis=1).max() > goal.radius - 0.012:
                continue
            if not hand_space(p + offset, angle, g.width, g.extra, others):
                continue
            if any(overlap(shape + p, o.poly) > 1.0e-7 for o, _ in nearby):
                continue
            score = min(radius, 6.0) * 0.025 + g.quality * 4.0 - abs(turn) * 0.025
            pairs.append((score, g, Drop(p, yaw)))
    return sorted(pairs, key=lambda opt: -opt[0])
