"""Metric straight-edge evidence for ambiguous lids in stationary RGB views."""

from dataclasses import replace
import time
import cv2 as cv
import numpy as np
from geometry import rect, box, wrap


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


def still(vision, images, q, qs=None, debug=None):
    """Use synchronous high-resolution edges while the arm is at rest."""
    info = debug if debug is not None else {}
    observation = vision.detect(images, q, qs, debug=info)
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
    observation.sec += time.monotonic() - t0
    return observation
