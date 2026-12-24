"""Metric straight-edge evidence for ambiguous lids in stationary RGB views."""

from dataclasses import replace
import time
import cv2 as cv
import numpy as np
from geometry import rect, box, wrap, bounds, rot


def support(cams, images, poly, z):
    """Look for each proposed edge in at least two different cameras.

    Sample short normal profiles along the middle 83% of the edge. A long
    colour step at the predicted position must exceed the local background
    of printed detail or noise. No particular colour or pattern is required.
    """
    tangent = np.roll(poly, -1, axis=0) - poly
    normal = tangent[:, ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    t = np.linspace(0.085, 0.915, 33)
    edge = poly[:, None] + t[None, :, None] * tangent[:, None]
    scan = np.arange(-7, 8) * 0.001
    pts = edge[None] + normal[None, :, None] * scan[:, None, None, None]
    scores = []
    for k, im in images.items():
        uv = cams[k].project(pts.reshape(-1, 2), z).reshape(len(scan), -1, 2).astype("f")
        v = cv.remap(im, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype("f")
        change = np.linalg.norm((v[4:] - v[:-4]).reshape(-1, 4, len(t), 3), axis=-1)
        contrast = np.minimum(1.0, change / 30).mean(-1)
        scores.append(contrast[3:8].max(0) - 0.5 * (contrast[0] + contrast[-1]))
    return np.sort(scores, axis=0)[-2]


def backed_box(obj, proposals, cams, images):
    if obj.kind != "contour" or obj.confidence > 0.55 or len(images) < 2:
        return obj
    # Trust a curved outline unless the different masks place the centre
    # inconsistently but agree on the axes of a possible enclosing box.
    candidates = [
        (k, x)
        for k, x in proposals
        if x.kind == "contour"
        and abs(x.height - obj.height) < 0.014
        and np.linalg.norm(x.xy - obj.xy) < 0.036
        and np.linalg.norm(x.size - obj.size) < 0.036
    ]
    if len({k for k, x in candidates}) < 2:
        return obj
    if not any(np.linalg.norm(x.xy - obj.xy) > 0.007 for k, x in candidates):
        return obj
    best = obj
    strongest = 0.0
    for k, x in candidates:
        if not any(
            j != k and abs(wrap(x.yaw - y.yaw, np.pi / 2)) < 0.070 for j, y in candidates
        ):
            continue
        centre, size, yaw = box(x.poly)
        if min(size) < 0.035 or np.linalg.norm(centre - obj.xy) > 0.025:
            continue
        poly = rect(centre, size, yaw)
        evidence = support(cams, images, poly, x.height)
        strength = evidence.mean()
        if evidence.min() > 0.40 and strength > max(0.54, strongest):
            best = replace(
                x,
                xy=centre,
                poly=poly,
                size=size,
                yaw=yaw,
                kind="box",
                confidence=max(obj.confidence, float(strength)),
            )
            strongest = strength
    return best


def complete_lid(obj, info, others):
    """When several cameras call part of a lid a side, triangulate the silhouette.

    At the estimated lid height a true side projects differently in each view.
    A patch still shared by widely separated cameras can be on the top face.
    Require the fragment to belong to this object and not a neighbouring lid.
    """
    from perception import grid_values, shape

    if obj.kind != "contour" or obj.views < 3:
        return obj
    z = obj.height
    ids = {
        k
        for k, x in info["proposals"]
        if abs(z - x.height) < 0.006 and np.linalg.norm(x.xy - obj.xy) < 0.032
    }
    if len(ids) < 3:
        return obj
    cams = info["cams"]
    eyes = np.stack([cams[k].eye[:2] - obj.xy for k in ids])
    eyes /= np.maximum(np.linalg.norm(eyes, axis=1, keepdims=True), 0.001)
    if (eyes @ eyes.T).min() > -0.55:
        return obj
    radius = int(np.clip(obj.size.max() * 1100, 85, 125))
    n = 2 * radius + 1
    grid = np.indices((n, n))[::-1].reshape(2, -1).T - radius
    pts = obj.xy + grid * 0.001
    fragment = np.zeros((n, n), "uint8")
    poly = np.rint((obj.poly - obj.xy) * 1000 + radius).astype("int32")
    cv.fillPoly(fragment, [poly], 1)
    shared = np.ones_like(fragment)
    for k in ids:
        m = info["maps"][k]
        uv = cams[k].project(pts, z).reshape(n, n, 2)
        area = grid_values(m[0], uv) + grid_values(m[2], uv)
        shared &= np.uint8(area > 0.55)
    base = cv.countNonZero(fragment)
    if cv.countNonZero(shared) < 1.30 * base:
        return obj
    clean = cv.morphologyEx(shared, cv.MORPH_OPEN, np.ones((3, 3), "uint8"))
    contours = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        if not 1.30 * base < cv.contourArea(c) < 2.85 * base or c.min() == 0 or c.max() >= n - 1:
            continue
        mask = cv.drawContours(np.zeros_like(clean), [c], -1, 1, -1)
        if cv.countNonZero(mask & fragment) < 0.90 * base:
            continue
        outline = (c[:, 0] - radius) * 0.001 + obj.xy
        if any(
            x is not obj
            and cv.pointPolygonTest(outline.astype("f"), tuple(x.xy), True) > -0.008
            for x in others
        ):
            continue
        improved = shape(outline, z, obj.confidence, len(ids))
        if improved is not None and np.linalg.norm(improved.xy - obj.xy) < 0.043:
            return improved
    return obj


def recover_crown(images, info):
    """Use the wrist silhouette to seed independent colours in the side views."""
    from perception import tree
    from canopy import volume

    if "wrist" not in info["maps"]:
        return
    cams = info["cams"]
    y, x = np.nonzero(info["maps"]["wrist"][3] > 0.55)
    if len(y) < 18000:
        return
    uv = np.array([[np.median(x), np.median(y)]])
    xy = cams["wrist"].xy(uv, 0.16)
    masks = {}
    for k in info["maps"]:
        img = images[k][::2, ::2]
        rgb = cv.GaussianBlur(img, (5, 5), 0).astype("f")
        total = rgb.sum(2, keepdims=True)
        rgb /= np.maximum(20, total)
        u, v = np.rint(cams[k].project(xy, 0.24)[0] / 2).astype(int)
        if not (10 <= u < img.shape[1] - 10 and 10 <= v < img.shape[0] - 10):
            continue
        centre = np.median(rgb[v-10:v+11,u-10:u+11].reshape(-1, 3), axis=0)
        mask = np.uint8((np.linalg.norm(rgb - centre, axis=-1) < 0.039) & (total[..., 0] > 38))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
        cnt = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        candidates = [c for c in cnt if cv.pointPolygonTest(c, (float(u), float(v)), False) >= 0]
        if not candidates:
            continue
        c = max(candidates, key=cv.contourArea)
        fill = cv.drawContours(np.zeros_like(mask), [c], -1, 1, -1)
        if not 0.012 * mask.size < fill.sum() < 0.41 * mask.size:
            continue
        masks[k] = {3: cv.resize(fill, images[k].shape[1::-1], interpolation=cv.INTER_NEAREST)}
    if len(masks) < 3 or "wrist" not in masks:
        return
    g = tree(masks, cams)
    if g and 0.126 < g.canopy < 0.325 and 0.060 < g.clearance < 0.205:
        return volume(g, masks, cams)


def straight_lines(camera, im):
    gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
    result = cv.createLineSegmentDetector().detect(gray)[0]
    if result is None:
        return np.empty((0, 2, 2))
    lines = result.reshape(-1, 2, 2)
    lines = lines[np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) > 12]
    return camera.xy(lines.reshape(-1, 2), 0.0).reshape(-1, 2, 2)


def printed_patch(poly, height, other, limit=0.20):
    """A small coplanar patch fully enclosed by the measured outer edges."""
    if abs(other.height - height) > 0.006:
        return False
    hull = cv.convexHull(other.poly.astype("f"))
    area = cv.contourArea(hull)
    return (
        area < limit * cv.contourArea(poly.astype("f"))
        and cv.intersectConvexConvex(poly.astype("f"), hull)[0] > 0.90 * area
    )


def fit_frame(obj, cams, lines, others):
    """Complete a fragmented lid only when the cameras agree on a rectangle."""
    # Lines on parallel planes retain their direction and scale about the camera.
    levels = obj.height + np.arange(-10, 11) * 0.002
    levels = levels[(levels >= 0.018) & (levels <= 0.14)]
    edges, sources = [], []
    for k, seg in lines.items():
        eye = cams[k].eye
        mid = seg + (eye[:2] - seg) * (obj.height / eye[2])
        length = np.linalg.norm(mid[:, 1] - mid[:, 0], axis=1)
        close = np.linalg.norm(mid.mean(1) - obj.xy, axis=1) < 0.205
        seg = seg[close & (length > 0.022) & (length < 0.24)]
        edges.append(seg[None] + (eye[:2] - seg)[None] * (levels[:, None, None, None] / eye[2]))
        sources.extend([k] * len(seg))
    # Two calibrated fixed cameras are available for the offline preview
    # without joint telemetry. Never drop to two votes on a 3/4-view input.
    required = min(3, len(lines))
    if required < 2 or len(set(sources)) < required or not len(levels):
        return obj
    src = np.array(sources)
    edges = np.concatenate(edges, axis=1) - obj.xy
    d = edges[len(levels) // 2, :, 1] - edges[len(levels) // 2, :, 0]
    length = np.linalg.norm(d, axis=1)
    angle = np.arctan2(d[:, 1], d[:, 0])
    diff = wrap(angle[None] - angle[:, None], np.pi / 2)
    # A row of stripes or a reflection can dominate a pooled histogram.
    # Each camera votes once for an orthogonal pair, not once per segment.
    parallel = np.abs(np.sin(angle[:, None] - angle[None])) < 0.15
    weight = np.exp(-0.5 * (diff / 0.045) ** 2) * length
    votes = []
    for k in lines:
        score = weight * (src == k)
        votes.append(np.sqrt((score * parallel).max(1) * (score * ~parallel).max(1)))
    rank = np.sort(votes, axis=0)[-required] + 0.3 * np.mean(votes, axis=0)
    # Nearby boxes and the table can have stronger axes than this lid.
    for _ in range(3):
        peak = int(rank.argmax())
        if rank[peak] <= 0:
            break
        rank[abs(diff[peak]) < 0.16] = 0
        aligned = abs(diff[peak]) < 0.095
        if aligned.sum() < 4 * required - 1:
            continue
        yaw = angle[peak] + np.average(diff[peak, aligned], weights=length[aligned])
        fitted = fit_axes(obj, others, cams, lines, src, edges, levels, angle, length, aligned, yaw, required)
        if fitted is not obj:
            return fitted
    return obj


def fit_axes(obj, others, cams, lines, src, edges, levels, angle, length, aligned, yaw, required):
    """Fit the four finite sides on a common plane, then verify them per view."""
    coords = edges @ rot(yaw)
    center = coords.mean(2)
    direction = np.abs(np.sin(angle - yaw)) < 0.15
    # For each possible height find four supporting lines around the mask.
    limits = []
    corroboration = []
    for axis in (0, 1):
        ids = np.flatnonzero(aligned & (direction == axis))
        if len(ids) < 2:
            return obj
        a = center[:, ids, axis]
        # Score possible edges by coverage in independent views, without
        # giving repeated segments in the same camera multiple votes.
        affinity = np.exp(-0.5 * ((a[:, :, None] - a[:, None, :]) / 0.006) ** 2)
        votes = np.stack([
            (affinity * np.where(src[ids] == k, length[ids], 0)).max(2) for k in lines
        ])
        for sign in (-1, 1):
            score = votes.sum(0) * (sign * a > 0.004)
            best = score.argmax(1)
            limits.append(a[np.arange(len(levels)), best])
            corroboration.append(score.max(1))
    strength = np.sum(corroboration, axis=0)
    z = np.argmax(strength)
    limits = np.array(limits)[:, z].reshape(2, 2)
    size = limits[:, 1] - limits[:, 0]
    if min(size) < 0.02 or max(size) > 0.235 or size.prod() > 0.027:
        return obj
    centre = obj.xy + rot(yaw) @ limits.mean(1)
    poly = rect(centre, size, yaw)
    if np.any(poly < bounds[:2] - 0.005) or np.any(poly > bounds[2:] + 0.005):
        return obj
    splits = []
    for x in others:
        if x is obj or printed_patch(poly, levels[z], x):
            continue
        if required == 3 and x.kind != "round" and printed_patch(poly, levels[z], x, 0.60):
            splits.append(x)
            continue
        adjacent = cv.convexHull(x.poly.astype("f"))
        if cv.intersectConvexConvex(poly.astype("f"), adjacent)[0] > 0.1 * cv.contourArea(adjacent):
            return obj
    lid = cv.convexHull(obj.poly.astype("f"))
    shared = cv.intersectConvexConvex(lid, poly.astype("f"))[0]
    if shared < 0.70 * cv.contourArea(lid) or size.prod() < 1.25 * cv.contourArea(lid):
        return obj
    # A distant parallel line does not count. Only the finite part
    # overlapping the proposed side provides evidence.
    witnesses, continuous = [], []
    for axis in (0, 1):
        uv = coords[z, :, :, 1 - axis]
        low, high = limits[1 - axis]
        overlap = (np.minimum(uv.max(1), high) - np.maximum(uv.min(1), low)) / (high - low)
        for side in limits[axis]:
            supported = (
                aligned & (direction == axis) & (overlap > 0.20)
                & (abs(center[z, :, axis] - side) < 0.009)
            )
            witnesses.append(set(src[supported]))
            continuous.append(set(src[supported & (overlap > 0.75)]))
    views = tuple(k for k in lines if sum(k in ids for ids in witnesses) >= 3)
    if len(views) < required and all(len(ids.intersection(views)) >= 2 for ids in witnesses):
        # If only a corner is in frame, two full views plus both incident
        # edges of that visible corner suffice. Two parallel lines never do.
        for k in lines:
            if k in views:
                continue
            uv = cams[k].project(poly, levels[z])
            visible = np.flatnonzero(((uv >= 0) & (uv < cams[k].wh)).all(1))
            if len(visible) == 1:
                a, b = ((0, 2), (1, 2), (1, 3), (0, 3))[visible[0]]
                if k in witnesses[a] and k in witnesses[b]:
                    views += (k,)
    if len(views) < required or any(len(ids.intersection(views)) < 2 for ids in witnesses):
        return obj
    for other in splits:
        # Never combine two substantial patches on proximity alone. One
        # unbroken line on each outer rail must bridge both patches in two
        # cameras. A through-going seam between them vetoes the merge.
        ab = (np.array([obj.xy, other.xy]) - obj.xy) @ rot(yaw)
        axis = int(np.argmax(abs(ab[1]) / size))
        if abs(ab[1, axis]) < 0.30 * size[axis]:
            return obj
        rail = 2 * (1 - axis)
        if len(continuous[rail].intersection(continuous[rail + 1], views)) < 2:
            return obj
        low, high = sorted(ab[:, axis])
        cross = coords[z, :, :, 1 - axis]
        lo, hi = limits[1 - axis]
        span = np.minimum(cross.max(1), hi) - np.maximum(cross.min(1), lo)
        between = (low < center[z, :, axis]) & (center[z, :, axis] < high)
        seam = aligned & (direction == axis) & between & (span > 0.90 * (hi - lo))
        if len(set(src[seam])) >= 2:
            return obj
    if size[1] > size[0]:
        size = size[::-1]
        yaw += np.pi / 2
    return replace(
        obj, xy=centre, poly=poly, size=size, yaw=wrap(yaw), height=float(levels[z]),
        kind="box", views=len(views), edge_views=views,
    )


def remove_ghosts(gifts, info):
    """Reject a stereo mismatch when each bright patch is already accounted for."""
    from perception import lid_support

    confirmed = [g for g in gifts if g.views >= 3]
    if len(info["maps"]) < 3 or len(confirmed) < 2:
        return gifts
    result = []
    for g in gifts:
        if g.views != 2:
            result.append(g)
            continue
        evidence = lid_support(g, info["maps"], info["cams"])
        matches = [k for k, value in evidence.items() if value > 0.50]
        if len(matches) != 2 or min(evidence.values()) >= 0.35:
            result.append(g)
            continue
        # Require distinct explanatory objects and a contradictory third
        # view. A partially occluded object on a stack keeps its own track.
        owners = []
        for k in matches:
            camera = info["cams"][k]
            patch = cv.convexHull(camera.project(g.poly, g.height).astype("f"))
            ids = set()
            for i, other in enumerate(confirmed):
                proj = cv.convexHull(camera.project(other.poly, other.height).astype("f"))
                if cv.intersectConvexConvex(patch, proj)[0] > 0.65 * cv.contourArea(patch):
                    ids.add(i)
            owners.append(ids)
        if not (all(owners) and owners[0].isdisjoint(owners[1])):
            result.append(g)
    return result


def still(vision, images, q, qs=None, debug=None):
    """Use synchronous high-resolution edges while the arm is at rest."""
    info = debug if debug is not None else {}
    boxes = getattr(vision, "boxes", None)
    if boxes is not None:
        info["defer_boxes"] = True
    observation = vision.detect(images, q, qs, debug=info)
    info.pop("defer_boxes", None)
    observation = refine_classic(observation, images, info)
    if boxes is not None and "maps" in info:
        start = time.monotonic()
        observation.gifts = boxes.measure(
            observation.gifts, images, info["maps"], info["cams"], debug
        )
        observation.sec += time.monotonic() - start
    return observation


def refine_classic(observation, images, info):
    if observation.goal is None and "maps" in info:
        start = time.monotonic()
        observation.goal = recover_crown(images, info)
        observation.sec += time.monotonic() - start
    if not info.get("proposals"):
        return observation
    t0 = time.monotonic()
    usable = {k: images[k] for k in observation.names}
    observation.gifts = [
        backed_box(complete_lid(obj, info, observation.gifts), info["proposals"], info["cams"], usable)
        for obj in observation.gifts
    ]
    # A high-confidence rectangular logo may itself be the false detection.
    # Try larger fragments first, keeping circles and the fixed-only preview.
    candidates = [
        i for i, g in enumerate(observation.gifts)
        if (len(usable) >= 3 and g.kind != "round") or (g.kind == "contour" and g.confidence <= 0.55)
    ]
    if candidates and len(usable) >= 2:
        lines = {k: straight_lines(info["cams"][k], im) for k, im in usable.items()}
        absorbed = set()
        gifts = observation.gifts
        for i in sorted(candidates, key=lambda i: -gifts[i].size.prod()):
            if i in absorbed:
                continue
            fitted = fit_frame(gifts[i], info["cams"], lines, gifts)
            if fitted is not gifts[i]:
                gifts[i] = fitted
                absorbed.update(
                    j for j, g in enumerate(gifts) if j != i and printed_patch(fitted.poly, fitted.height, g, 0.60)
                )
        observation.gifts = [g for j, g in enumerate(gifts) if j not in absorbed]
        observation.gifts = remove_ghosts(observation.gifts, info)
    observation.sec += time.monotonic() - t0
    return observation
