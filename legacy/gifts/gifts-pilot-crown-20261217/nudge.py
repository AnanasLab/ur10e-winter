"""Reacquire a newly released box from synchronized RGB before a short slide."""
from dataclasses import replace
import time

import cv2 as cv
import numpy as np
from geometry import rig, rot, wrap
from packing import area, overlap
from slide import track, run


def lid_pose(box, images, q, qs=None):
    """Fit the known rectangle to finite segments in the top plane.

    An exposed corner alone does not determine the centre of an unknown
    rectangle. Use the dimensions measured before picking up this box.
    """
    axes = rot(box.yaw)
    cams = rig(q, qs)
    lines = []
    detector = cv.createLineSegmentDetector()
    for name, im in images.items():
        if name not in cams:
            continue
        cam = cams[name]
        uv = cam.project(box.poly, box.height)
        x, y = np.maximum(0, np.floor(uv.min(0) - 25)).astype(int)
        u, v = np.minimum(im.shape[1::-1], np.ceil(uv.max(0) + 25)).astype(int)
        if u - x < 20 or v - y < 20:
            continue
        segments = detector.detect(cv.cvtColor(im[y:v, x:u], cv.COLOR_RGB2GRAY))[0]
        if segments is None:
            continue
        xy = cam.xy(segments.reshape(-1, 2) + [x, y], box.height)
        ends = ((xy - box.xy) @ axes).reshape(-1, 2, 2)
        delta = ends[:, 1] - ends[:, 0]
        length = np.linalg.norm(delta, axis=1)
        mid = ends.mean(1)
        angle = np.arctan2(delta[:, 1], delta[:, 0])
        for a in range(2):
            b = 1 - a
            da = wrap(angle - b * np.pi / 2)
            offset = mid[:, a] - np.sign(mid[:, a]) * box.size[a] / 2
            mask = ((abs(da) < 0.15) & (abs(offset) < 0.016)
                    & (abs(mid[:, b]) < box.size[b] / 2) & (length > 0.019))
            for i in np.flatnonzero(mask):
                lines.append((name, a, np.sign(mid[i, a]), length[i], da[i],
                              offset[i] - (2*a - 1)*mid[i, b]*np.tan(da[i])))
    if not lines:
        return
    # Prefer long edges. Count a side at most once per camera.
    lines.sort(key=lambda t: -t[3])
    yaw = lines[0][4]
    shifts, views, angles, sides = [], set(), [], set()
    for a in range(2):
        matches = [t for t in lines if t[1] == a and abs(t[4]-yaw) < 0.065]
        if not matches:
            return
        best = max(matches, key=lambda x: sum(t[3] for t in matches if abs(t[5]-x[5]) < 0.005))
        offsets = []
        for name, axis, sign, length, da, offset in matches:
            key = (name, axis, sign)
            if abs(offset - best[5]) > 0.005 or key in sides:
                continue
            sides.add(key)
            views.add(name)
            angles.append(da)
            offsets.append(offset)
        shifts.append(np.median(offsets))
    if len(views) < 2 or len({key[1:] for key in sides}) < 3:
        return
    xy = box.xy + axes @ shifts
    yaw = box.yaw + np.median(angles)
    return replace(box, xy=xy, yaw=yaw, poly=box.at(xy, yaw), views=len(views),
                   edge_views=tuple(sorted(views)))


def reacquire(box, seen, images, q, qs=None):
    # World intentionally smooths small displacements of packed gifts.
    # For contact, use the actual measurement before this smoothing.
    fragment = False
    for b in sorted(seen.gifts, key=lambda x: np.linalg.norm(x.xy - box.xy)):
        if b.views < 2 or b.support > 0.005:
            continue
        if b.uid >= 0 and b.uid != box.uid:
            continue
        if (b.kind == "box" and abs(b.height-box.height) <= 0.010
                and np.linalg.norm(b.xy-box.xy) <= 0.032
                and np.linalg.norm(box.size-b.size) <= 0.015):
            yaw = b.yaw
            if abs(box.size[0]-box.size[1]) < 0.008:
                yaw = box.yaw + wrap(yaw-box.yaw, np.pi/2)
            return replace(box, xy=b.xy.copy(), poly=box.at(b.xy, yaw), yaw=yaw,
                           views=b.views, edge_views=b.edge_views)
        # A cropped top face biases triangulated height. Only use it to
        # request a rigid multi-camera fit at the original lid height.
        if (abs(b.height-box.height) <= 0.016
                and overlap(b.poly, box.poly) > 0.60 * area(b.poly)):
            fragment = True
    if fragment:
        return lid_pose(box, images, q, qs)


def after_release(planner, world, seen, images, q, width, log, qs=None):
    box, world.pending_nudge = world.pending_nudge, None
    if box is None or not planner.allow_slide or not world.goal or world.goal.mode != "tree":
        return
    obj = reacquire(box, seen, images, q, qs)
    if obj is None:
        log("nudge_skip", uid=box.uid, reason="unconfirmed_pose")
        return
    world.objects = [obj if o.uid == obj.uid else o for o in world.objects]
    world.hidden.discard(obj.uid)
    others = [o for o in world.objects if o.uid != obj.uid]
    delta = obj.xy - world.goal.xy
    r = np.linalg.norm(delta)
    alpha = np.arctan2(delta[1], delta[0])
    face = alpha + wrap(obj.yaw - alpha, np.pi/2)
    deadline = time.monotonic() + 1.4
    planner.reasons.clear()
    # Slide approximately normal to the exposed face. The contact stroke
    # is bounded even when the direction does not pass through the trunk.
    angles = [face]
    if 0.01 < abs(face-alpha) < 0.20:
        angles.append(alpha)
    # Turn the wrist away from the adjacent rail. The push direction
    # remains normal to the box, regardless of the wrist azimuth.
    sign = -1 if np.cos(face) * np.sin(face) >= 0 else 1
    # The final few mm matter for large boxes with almost no spare room.
    # Include the shortest useful stroke even if it falls between grid points.
    first, last = max(0.135, r - 0.060), min(0.195, r - 0.01001)
    radii = np.r_[np.arange(first, last, 0.005), last] if first <= last else ()
    for radius in radii:
        for angle in angles:
            line = track(obj, world.goal, others, angle, radius, min_travel=0.010)
            if line is None or line[2] > 0.0601:
                continue
            for swivel in (0, sign * 62, -sign * 62, sign * 85, -sign * 85):
                if time.monotonic() >= deadline:
                    break
                if swivel and abs(angle - face) > 0.001:
                    continue
                options = (dict(swivel=swivel, pitches=(22, 34, 46, 57), gap=0.017)
                           if swivel else {})
                plan = run(planner, q, width, obj, world.goal, others, angle, line,
                           deadline, **options)
                if plan:
                    plan.slide_kind = "after_release"
                    log("nudge", uid=obj.uid, measured=obj.xy, before=r, target=radius,
                        stroke=line[2], views=obj.views, swivel_deg=swivel)
                    return plan
            if time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            break
    log("nudge_skip", uid=obj.uid, reason="clearance", before=r,
        issues=planner.reasons.most_common(3))

