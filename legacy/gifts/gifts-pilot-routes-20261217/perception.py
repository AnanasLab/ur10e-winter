"""RGB-only measurements. The policy never reads a seed, simulator state or score."""

from dataclasses import dataclass, field
from pathlib import Path
import time
import numpy as np
import cv2 as cv
from geometry import rig, bounds, rot, rect, hull, box, circles, wrap, Q0


@dataclass
class Gift:
    xy: np.ndarray
    poly: np.ndarray
    height: float
    yaw: float
    size: np.ndarray
    kind: str
    confidence: float = 1.0
    views: int = 1
    uid: int = -1
    support: float = 0.0
    edge_views: tuple = ()  # Distinct cameras supporting the fitted outer rectangle.

    def at(self, p, a):
        return (self.poly - self.xy) @ rot(a - self.yaw).T + p


@dataclass
class Goal:
    mode: str
    xy: np.ndarray
    radius: float = 0.2
    canopy: float = 0.2
    clearance: float = 0.12
    rim: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    profile: object = None
    views: int = 0

    def edge(self, a):
        if len(self.rim) < 5:
            return self.canopy
        d = self.rim - self.xy
        r = np.linalg.norm(d, axis=1)
        da = np.abs(wrap(np.arctan2(d[:, 1], d[:, 0]) - a, 2 * np.pi))
        m = (da < 0.45) & (r > 0.05)
        return float(np.percentile(r[m], 90)) if m.sum() >= 3 else self.canopy


@dataclass
class Observation:
    gifts: list
    goal: object
    sec: float = 0.0
    names: tuple = ()


def poly_sample(poly, n):
    edges = np.roll(poly, -1, axis=0) - poly
    length = np.linalg.norm(edges, axis=1)
    s = np.r_[0.0, length.cumsum()]
    u = np.arange(n) * s[-1] / n
    k = np.clip(np.searchsorted(s, u, "right") - 1, 0, len(poly) - 1)
    return poly[k] + edges[k] * ((u - s[k]) / np.maximum(1e-8, length[k]))[:, None]


def shape(p, z, conf, views):
    p = np.asarray(p, dtype="f")
    tol = 0.0019
    simple = cv.approxPolyDP(p, tol, True).reshape(-1, 2).astype(float)
    if len(simple) < 3:
        return
    c, size, a = box(simple)
    area = cv.contourArea(p)
    hull_area = cv.contourArea(cv.convexHull(p))
    ratio = area / max(size.prod(), 0.0001)
    # A 20 mm square has only 400 mm² of lid. Allow for edge erosion.
    if min(size) < 0.011 or max(size) > 0.335 or not 0.00015 < area < 0.068:
        return
    m = cv.moments(p)
    cen = np.array([m["m10"], m["m01"]]) / m["m00"]
    # A missing patch at one corner can turn a box into a concave mask.
    # Check the external faces of its convex envelope before treating a
    # segmentation cut as a suitable notch for a fingertip.
    rectangular = ratio > 0.86 and area / hull_area > 0.92
    samples = poly_sample(simple, 120)
    if not rectangular and ratio > 0.75 and area > 0.86 * hull_area:
        cover = cv.contourArea(cv.convexHull(simple.astype("f"))) / size.prod()
        if cover > 0.81:
            coords = (samples - c) @ rot(a)
            # Three well supported edges and a visible part of the fourth.
            tolerance = np.clip(0.04 * min(size), 0.002, 0.005)
            lengths = [
                np.sum(np.abs(coords[:, i] - side * size[i] / 2) < tolerance)
                for i in range(2)
                for side in (-1, 1)
            ]
            rectangular = cover > 0.86 and min(lengths) >= 5 and sorted(lengths)[1] >= 12
            if not rectangular and min(lengths) >= 7:
                # A single missing corner shifts the centroid towards the
                # opposite corner. Two full perpendicular faces and three
                # measured corners still locate the actual rectangle.
                corners = rect(c, size, a)
                near = np.linalg.norm(corners[:, None] - samples[None], axis=2).min(axis=1)
                rectangular = (
                    max(lengths[:2]) >= 25
                    and max(lengths[2:]) >= 25
                    and np.count_nonzero(near < 0.006) >= 3
                )
    # Refit long straight edges. Isolated pixels on a corner should not turn a box.
    if rectangular:
        angles = np.arange(-12, 12.1, 0.5) * np.pi / 180 + a
        axes = np.stack([rot(v) for v in angles])
        xy = (samples - c) @ axes
        low, high = np.percentile(xy, [3, 97], axis=1)
        k = np.argmin(np.prod(high - low, axis=1))
        a = wrap(angles[k])
        c = c + axes[k] @ ((low[k] + high[k]) * 0.5)
        size = high[k] - low[k]
        if size[1] > size[0]:
            size = size[::-1]
            a = wrap(a + np.pi / 2)
        poly = rect(c, size, a)
        kind = "box"
    else:
        rad = np.linalg.norm(poly_sample(simple, 80) - cen, axis=1)
        if (
            rad.std() / rad.mean() < 0.039
            and len(cv.approxPolyDP(cv.convexHull(p), 0.0032, True)) >= 9
            and area / hull_area > 0.96
        ):
            kind = "round"
            c = cen
            size[:] = 2 * np.median(rad)
            a = 0
            poly = circles(c, size[0] / 2)
        else:
            c = cen
            kind = "contour"
            poly = simple
    return Gift(c, poly, float(z), float(a), size, kind, float(conf), views)


def marked_arcs(mask, cam, centre):
    """Count ten-degree sectors with a red stripe against both flanks.

    A red lid, branch or ornament can supply points at the correct radius
    in many directions. Require a narrow band on the table in those directions.
    """
    a = np.arange(180) * np.pi / 90.0
    d = np.stack([np.cos(a), np.sin(a)], axis=1)
    radii = np.array([0.174, 0.181, 0.191, 0.193, 0.195, 0.197, 0.199, 0.209, 0.216])
    xy = centre + radii[:, None, None] * d
    uv = np.rint(cam.project(xy.reshape(-1, 2), 0.002)).astype(int)
    keep = ((uv >= 0) & (uv < cam.wh)).all(axis=1)
    samples = np.zeros(len(uv), bool)
    samples[keep] = mask[uv[keep, 1], uv[keep, 0]]
    red = samples.reshape(len(radii), -1)
    visible = keep.reshape(len(radii), -1).all(axis=0)
    band = red[2:7].sum(axis=0) >= 2
    contrast = ~red[:2].all(axis=0) & ~red[-2:].all(axis=0)
    return int(((band & contrast & visible).reshape(36, 5).sum(axis=1) >= 2).sum())


def color_ring(img, cam):
    # Restrict to red candidates on the table. Fit a metric circle to distributed arcs.
    r, g, b = [v.astype(np.int16) for v in cv.split(img)]
    mask = (r > 67) & (r > g * 1.45) & (r > b * 1.32) & (r - g > 34)
    y, x = np.nonzero(mask)
    if len(x) < 130:
        return
    p = cam.xy(np.column_stack((x, y))[:: max(1, len(x) // 3800)], 0.002)
    p = p[((p > bounds[:2]) & (p < bounds[2:])).all(1)]
    if len(p) < 120:
        return
    rng = np.random.default_rng(794)
    u, v = p[rng.integers(len(p), size=(2, 400))]
    dv = v - u
    d = np.linalg.norm(dv, axis=1)
    ok = (d > 0.09) & (d < 0.391)
    if not ok.any():
        return
    b = (u + v)[ok] * 0.5
    n = dv[ok, ::-1] * [-1, 1] / d[ok, None]
    f = np.sqrt(np.maximum(0.195**2 - (d[ok] / 2) ** 2, 0))[:, None] * n
    centers = np.vstack((b + f, b - f))
    centers = centers[((centers > bounds[:2] + 0.159) & (centers < bounds[2:] - 0.159)).all(1)]
    if not len(centers):
        return
    pts = p[::4]
    err = np.hypot(centers[:, 0, None] - pts[:, 0], centers[:, 1, None] - pts[:, 1]) - 0.195
    c = centers[np.argmax((abs(err) < 0.007).sum(1))]
    for tol in [0.012, 0.008, 0.0065]:
        d = np.linalg.norm(p - c, axis=1)
        i = abs(d - 0.195) < tol
        if i.sum() < 64:
            return
        c = c + np.linalg.lstsq((p[i] - c) / d[i, None], d[i] - 0.195, rcond=None)[0]
    a = np.arctan2(*(p[i] - c).T[::-1])
    bins = np.unique(np.floor(a * 18 / np.pi)).size
    if bins >= 13:
        support = marked_arcs(mask, cam, c)
        if support >= 9:
            return c, min(bins, support)


def tree(maps, cams):
    # Silhouette bearings locate the axis. Estimate the skirt in 3D from multiple views.
    lines = []
    rims = {}
    guess = []
    for k, m in maps.items():
        cs = cv.findContours((m[3] > 0.5).astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
        if not cs:
            continue
        c = max(cs, key=cv.contourArea)
        if cv.contourArea(c) < 6500:
            continue
        p = c[:, 0]
        cam = cams[k]
        if k == "wrist":
            footprint = cam.xy(p, 0.125).astype("f")
            mass = cv.moments(footprint)
            if mass["m00"] > 1.0e-7:
                guess.append(np.array([mass["m10"], mass["m01"]]) / mass["m00"])
            rims[k] = p
            continue
        rays = cam.rays(p)
        a = np.arctan2(rays[:, 1], rays[:, 0])
        mid = np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))
        a = wrap(a - mid, 2 * np.pi)
        l, r = np.percentile(a, [0.8, 99.2])
        if r - l < 0.17:
            continue
        v = mid + (l + r) / 2
        # Estimate the vertical axis from many independent horizontal slices.
        # One branch, an ornament or a clipped edge can bias both angular extrema.
        # The slices live in angular space so tilted camera mounts are allowed.
        el = np.arctan2(rays[:, 2], np.linalg.norm(rays[:, :2], axis=1))
        low, high = np.percentile(el, [1, 99])
        if high - low > 0.045:
            ids = np.clip(((el - low) * 40 / (high - low)).astype(int), 0, 39)
            left = np.full(40, np.inf)
            right = np.full(40, -np.inf)
            np.minimum.at(left, ids, a)
            np.maximum.at(right, ids, a)
            good = (right - left) > 0.10
            if good.sum() >= 8:
                v = mid + 0.5 * np.median(left[good] + right[good])
        n = np.array([-np.sin(v), np.cos(v)])
        lines.append((n, n @ cam.eye[:2], cam.eye[:2], np.sin((r - l) / 2), k))
        rims[k] = p
    # A single wrist centroid is not a bearing pair. When the crown is
    # clipped by the image it can lie on top of an unrelated package.
    if len(lines) < 2:
        return
    A = [l[0] for l in lines]
    B = [l[1] for l in lines]
    # Only use the overhead centre when the side baselines are insufficient.
    # Perspective can magnify high branches in the wrist camera.
    if guess and np.linalg.cond(A) > 4.5:
        weight = 0.16
        A.extend(np.eye(2) * weight)
        B.extend(guess[0] * weight)
    xy = np.linalg.lstsq(A, B, rcond=None)[0]
    if np.any(abs(xy) > [0.64, 0.27]):
        return
    radius = np.median([np.linalg.norm(xy - eye) * sn for _, _, eye, sn, _ in lines])
    radius = np.clip(radius, 0.09, 0.37)
    bottoms = []
    for _, _, eye, sn, k in lines:
        ray = cams[k].rays(rims[k])
        # First intersection with the radius inferred from the visual hull.
        b = eye - xy
        a = (ray[:, :2] ** 2).sum(1)
        v = np.einsum("ij,j->i", ray[:, :2], b)
        disc = v * v - a * (b @ b - radius * radius)
        valid = (disc > 0) & (v < 0)
        if valid.sum() > 10:
            t = (-v[valid] - np.sqrt(disc[valid])) / a[valid]
            heights = cams[k].eye[2] + ray[valid, 2] * t
            bottoms.append(np.percentile(heights, 5))
    if not bottoms:
        return
    clearance = float(np.clip(np.median(bottoms), 0.025, 0.3))
    rim = cams["wrist"].xy(rims["wrist"], clearance) if "wrist" in rims else np.empty((0, 2))
    return Goal("tree", xy, 0.2, float(radius), clearance, rim, views=len(rims))


def instances(m):
    top, core, side, tree, border = m
    ok = (top > 0.48) & (tree < 0.5)
    inner = ((core > 0.55) & (top > 0.55) & (border < 0.4)).astype(np.uint8)
    num, lab, stats, centers = cv.connectedComponentsWithStats(inner)
    if num < 2:
        return []
    regions = []
    # Two adjacent lids can share a thin, low-confidence bridge. Use only
    # stable interior pixels as seeds, then restore the full silhouette by
    # nearest-seed assignment. Keep a single component on broken decoration.
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 26 or w < 5 or h < 5:
            continue
        region = np.s_[y : y + h, x : x + w]
        if area > 620:
            local = lab[region]
            own = local == i
            strong = own & (core[region] > 0.85) & (top[region] > 0.85) & (border[region] < 0.15)
            seeds = cv.erode(
                strong.astype("uint8"),
                np.ones((3, 3), "uint8"),
                borderType=cv.BORDER_CONSTANT,
                borderValue=0,
            )
            count, cc, st, _ = cv.connectedComponentsWithStats(seeds)
            keep = np.flatnonzero(st[1:, -1] > max(100, 0.125 * area)) + 1
            if len(keep) >= 2 and np.sum(st[keep, -1]) > 0.62 * area:
                _, near = cv.distanceTransformWithLabels(
                    (~np.isin(cc, keep)).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_CCOMP
                )
                for j in range(1, len(keep) + 1):
                    mask = own & (near == j)
                    u, v, r, s = cv.boundingRect(mask.astype("uint8"))
                    local[mask] = num
                    regions.append((num, x + u, y + v, r, s, int(mask.sum())))
                    num += 1
                continue
        regions.append((i, x, y, w, h, area))
    out = []
    for i, x, y, w, h, area in regions:
        if area < 26 or w < 5 or h < 5:
            continue
        x0 = max(0, x - 12)
        y0 = max(0, y - 12)
        roi = np.s_[y0 : y + h + 12, x0 : x + w + 12]
        own = lab[roi] == i
        d = cv.distanceTransform((~own).astype("uint8"), cv.DIST_L2, 5)
        free = (lab[roi] == 0) | own
        if not free.all():
            other = cv.distanceTransform(free.astype("uint8"), cv.DIST_L2, 5)
            free = d <= other
        mask = ((d <= 8) & ok[roi] & free).astype("uint8")
        cs = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        if not cs:
            continue
        c = max(cs, key=cv.contourArea)
        pixels = cv.contourArea(c)
        if pixels < 75:
            continue
        small = area < 180 or w < 13 or h < 12 or pixels < 340
        out.append((c[:, 0] + [x0, y0], float(top[roi][own].mean()), small))
    return out


def grid_values(im, uv):
    # OpenCV remaps without a Python loop over candidate heights.
    x = np.ascontiguousarray(
        np.nan_to_num(uv, nan=-10.0, posinf=-10.0, neginf=-10.0).clip(-8, 16384), dtype=np.float32
    )
    return cv.remap(im, x, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0.25)


def height(contour, src, maps, cams, levels):
    uv = poly_sample(contour, 64)
    rays = src.rays(uv)
    # Contour samples on either side of the edge, including concavities.
    tangent = np.roll(uv, -2, axis=0) - np.roll(uv, 2, axis=0)
    normal = tangent[:, ::-1] * [-1, 1]
    if cv.contourArea(uv.astype("f"), oriented=True) < 0:
        normal *= -1
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 0.01)
    edges = np.vstack([uv, uv + normal * 4.5, uv - normal * 4.5])
    rays = src.rays(edges)
    pts = src.eye + rays[None] * ((levels[:, None, None] - src.eye[2]) / rays[None, :, 2:])
    scores = []
    for k, m in maps.items():
        if k == src.name:
            continue
        px = cams[k].pixels(pts).reshape(len(levels), -1, 2)
        edge = grid_values(m[4], px[:, :64])
        z = grid_values(m[0], px)
        inside, outside = z[:, 64:128], z[:, 128:]
        v = (inside - outside) * 0.63 + edge * 0.37
        scores.append(v.mean(1))
    if not scores:
        return 0.045, 0, 0.0
    scores = np.array(scores)
    strength = np.clip((scores.max(1) - np.median(scores, axis=1)) / 0.25, 0.01, 1.0)
    rank = (scores * strength[:, None]).sum(0)
    idx = int(np.argmax(rank))
    close = abs(levels - levels[idx]) < 0.0031
    z = np.average(levels[close], weights=np.exp((rank[close] - rank[idx]) * 22))
    return z, int((scores[:, idx] > 0.16).sum()), float(rank[idx] / strength.sum())


def lid_options(poly, image):
    """Keep the original mask and possible faces separated by a shading edge.

    Both polarities are allowed. A printed patch alone is not a detection.
    """
    yield cv.convexHull(poly.astype("f"))[:, 0]
    x, y, w, h = cv.boundingRect(poly.astype("f"))
    gray = cv.cvtColor(image[y : y + h, x : x + w], cv.COLOR_RGB2GRAY)
    mask = cv.fillPoly(np.zeros_like(gray), [(poly - [x, y]).astype("i")], 1)
    values = gray[mask != 0]
    threshold, _ = cv.threshold(values, 0, 255, cv.THRESH_OTSU)
    for polarity in (gray > threshold, gray <= threshold):
        region = np.uint8(polarity & (mask != 0))
        if not 0.15 < region.sum() / len(values) < 0.85:
            continue
        outlines = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        patch = max(outlines, key=cv.contourArea)
        face = cv.convexHull(patch)
        if cv.contourArea(patch) >= max(24, 0.60 * cv.contourArea(face)):
            yield (face[:, 0] + [x, y]).astype("f")


def lid_agreement(lid, src, dst, alternatives, levels):
    """IoU of projected top faces, counting only the part inside the other frame."""
    rays = src.rays(lid)
    xyz = src.eye + rays[None] * ((levels[:, None, None] - src.eye[2]) / rays[None, :, 2:])
    pixels = dst.pixels(xyz).reshape(len(levels), -1, 2).astype("f")
    frame = rect(dst.wh / 2 - 0.5, dst.wh, 0.0).astype("f")
    scores = np.zeros(len(levels))
    for i, uv in enumerate(pixels):
        if not np.any(((uv >= 0) & (uv < dst.wh)).all(1)):
            continue
        hull = cv.convexHull(uv)
        area, visible = cv.intersectConvexConvex(hull, frame)
        if area < max(24, 0.15 * cv.contourArea(hull)):
            continue
        for other in alternatives:
            shared = cv.intersectConvexConvex(visible, other)[0]
            union = area + cv.contourArea(other) - shared
            if 0 < shared <= union:
                scores[i] = max(scores[i], shared / union)
    return scores


def match_lid(options, src, cams, faces, levels):
    """Recover a box by matching the same face across cameras at a common height."""
    best = None
    for lid in options:
        votes = [
            lid_agreement(lid, src, cams[k], others, levels)
            for k, others in faces.items() if k != src.name and others
        ]
        if not votes:
            continue
        votes = np.stack(votes)
        i = np.maximum(0, votes - 0.40).sum(0).argmax()
        conf = float(votes[:, i].max())
        if conf < 0.50 or (best and conf <= best.confidence):
            continue
        z = levels[i]
        obj = shape(src.xy(lid, z), z, conf, 1 + int((votes[:, i] > 0.40).sum()))
        if obj is not None and obj.kind == "box":
            best = obj
    return best


def lid_support(obj, maps, cams):
    """Fraction of the interior explained by a gift in each unobstructed view."""
    points = obj.xy + 0.70 * (poly_sample(obj.poly, 40) - obj.xy)
    evidence = {}
    for k, m in maps.items():
        uv = cams[k].project(points, obj.height)
        visible = ((uv >= 0) & (uv < cams[k].wh - 1)).all(1)
        if visible.mean() < 0.75:
            continue
        samples = uv[visible][None]
        if grid_values(m[3], samples).mean() > 0.25:
            continue
        evidence[k] = float(grid_values(m[0], samples).mean())
    return evidence


def consensus(proposals, maps=None, cams=None):
    """Resolve occlusions and merged masks before choosing the top footprint.

    A merged overhead mask is superseded by several well-supported smaller
    objects from oblique views. Do not assume that the wrist camera is present.
    """
    if not proposals:
        return []
    xy = np.stack([o.xy for _, o in proposals])
    sizes = np.stack([o.size for _, o in proposals])
    z = np.array([o.height for _, o in proposals])
    area = np.array([abs(cv.contourArea(o.poly.astype("f"))) for _, o in proposals])
    delta = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    ds = np.linalg.norm(sizes[:, None] - sizes[None], axis=2)
    dz = np.abs(z[:, None] - z[None])
    vote = np.exp(-0.5 * ((delta / 0.009) ** 2 + (ds / 0.016) ** 2 + (dz / 0.006) ** 2))
    hulls = [hull(o.poly).astype("f") for _, o in proposals]
    evidence = [lid_support(o, maps, cams) if maps else {} for _, o in proposals]
    support = np.array([sum(v > 0.65 for v in m.values()) for m in evidence])
    # For equal vote counts, distinguish a third view seeing the lid from
    # a third view seeing background. Occluded/out-of-frame views are absent.
    third = [sorted(m.values())[-3] if len(m) >= 3 else 0.0 for m in evidence]
    ranked = []
    for i, (k, o) in enumerate(proposals):
        bonus = 0.064 if k == "wrist" else 0.022 if k == "shoulder_down" else 0.0
        score = o.confidence + 0.033 * o.views + bonus + 0.078 * (vote[i].sum() - 1)
        # A visible side may extend a lid along one camera's viewing ray.
        # Prefer the shape whose interior agrees in more independent views.
        if o.kind == "box":
            score += 0.06 * support[i]
        # A band can split one long top face into two confident fragments.
        # Prefer a full footprint seen independently from at least two views.
        if vote[i].sum() > 1.60 and o.kind == "box":
            nested = (
                (delta[i] > 0.02)
                & (delta[i] < o.size[0] * 0.47)
                & (area < 0.72 * area[i])
                & (dz[i] < 0.004)
            )
            if any(
                cv.pointPolygonTest(o.poly.astype("f"), tuple(xy[j]), False) >= 0
                for j in np.flatnonzero(nested)
            ):
                score += 0.175
        # An oblique view often sees only a strip above a nearer package or
        # the table edge. Prefer a corroborated complete top at the same height.
        # A small, sharp fragment must not displace the larger footprint.
        penalty = 0.0
        candidates = (dz[i] < 0.006) & (delta[i] < 0.065) & (area > 1.09 * area[i]) & (delta[i] > 0.0035)
        for j in np.flatnonzero(candidates):
            other, large = proposals[j]
            if k == other or large.confidence < max(0.23, 0.60 * o.confidence):
                continue
            if o.kind in ("round", "box") and large.kind == "contour":
                continue
            if o.kind == large.kind == "box" and (
                support[i] > support[j]
                or (support[i] == support[j] and third[i] > 0.5 and third[i] > third[j])
            ):
                continue
            # A lid joining a nearby surface often gives an enlarged rectangle.
            # Trust the smaller rectangle if its edges agree across views.
            if (
                o.kind == "box"
                and large.kind == "box"
                and o.confidence > 0.58
                and o.confidence > large.confidence + 0.08
            ):
                continue
            if dz[i, j] > 0.0025 and o.confidence > large.confidence + 0.10:
                continue
            if o.confidence > large.confidence + 0.035 and vote[i].sum() > vote[j].sum() + 0.24:
                continue
            share = cv.intersectConvexConvex(hulls[i], hulls[j])[0] / area[i]
            if share > 0.76 and (large.size[0] < 0.163 or large.kind == "box" or vote[j].sum() > 1.54):
                loss = min(0.38, 0.68 * (1.0 - area[i] / area[j]))
                if large.kind == "contour" and large.confidence < 0.83 * o.confidence:
                    loss *= 0.76
                penalty = max(penalty, loss)
        if o.kind in ("round", "box"):
            score += 0.026
        ranked.append((score - penalty, i))
    chosen = []
    for score, i in sorted(ranked, reverse=True):
        k, o = proposals[i]
        # A chance match to a different object's silhouette does not count
        # as a second view when other cameras see clear background here.
        if o.views == 2 and sum(v < 0.35 for v in evidence[i].values()) >= 2:
            claimed = False
            for name, strength in evidence[i].items():
                if name == k or strength < 0.50:
                    continue
                cam = cams[name]
                projected = cv.convexHull(cam.project(o.poly, o.height).astype("f"))
                for j in chosen:
                    other = proposals[j][1]
                    visible = cv.convexHull(cam.project(other.poly, other.height).astype("f"))
                    if cv.intersectConvexConvex(projected, visible)[0] > 0.65 * cv.contourArea(projected):
                        claimed = True
                        break
            if claimed:
                continue
        if any(delta[i, j] < min(0.045, 0.40 * (min(o.size) + min(sizes[j]))) for j in chosen):
            continue
        reject = False
        for j in chosen:
            if delta[i, j] > 0.21:
                continue
            intersection = cv.intersectConvexConvex(hulls[i], hulls[j])[0]
            if intersection > 0.34 * min(area[i], area[j]):
                reject = True
                break
        if reject:
            continue
        chosen.append(i)
    return [proposals[i][1] for i in chosen]


class Vision:
    def __init__(self, path=None, threads=3, *, temporal=False):
        from canopy import CrownViews

        self.crown = CrownViews() if temporal else None
        cv.setNumThreads(threads)
        from box_pipeline import Boxes

        model = Path(path) if path else Path(__file__).with_name("seg.onnx")
        self.net = cv.dnn.readNetFromONNX(str(model))
        self.boxes = Boxes(model.parent) if all(
            (model.parent / name).is_file() for name in ("detector.onnx", "edges.onnx")
        ) else None

    def maps(self, imgs):
        maps = {}
        for k, im in imgs.items():
            if im is None:
                continue
            bgr = cv.cvtColor(im, cv.COLOR_RGB2BGR)
            h, w = im.shape[:2]
            scale = 0.78 if k == "shoulder_down" else 0.88
            size = (int(round(w * scale / 16)) * 16, int(round(h * scale / 16)) * 16)
            self.net.setInput(cv.dnn.blobFromImage(bgr, 1 / 127.5, size, (127.5,) * 3))
            out = self.net.forward()[0]
            maps[k] = np.stack([cv.resize(1 / (1 + np.exp(-v.clip(-20, 20))), (w, h)) for v in out])
        return maps

    def detect(self, imgs, q=Q0, per_camera=None, debug=None):
        st = time.monotonic()
        cams = rig(q, per_camera)
        # Ignore a failed feed on its own. One invalid frame must not corrupt
        # triangulation or prevent the other cameras from being processed.
        usable = {
            k: im
            for k, im in imgs.items()
            if k in cams
            and isinstance(im, np.ndarray)
            and im.ndim == 3
            and im.shape[2] == 3
            and im.dtype == np.uint8
            and tuple(cams[k].wh) == im.shape[1::-1]
            and np.ptp(im[::17, ::17]) > 0
        }
        maps = self.maps(usable)
        goals = []
        for k in ("wrist", "shoulder_down", "left", "right"):
            if k in maps:
                r = color_ring(imgs[k], cams[k])
                if r is not None:
                    goals.append(r)
        # Red wrapping and baubles can yield isolated arcs. True markings agree
        # on the same table point after undoing perspective in each camera.
        support = max(
            ([b for b in goals if np.linalg.norm(a[0] - b[0]) < 0.018] for a in goals),
            key=lambda xs: (len(xs), sum(n for _, n in xs)),
            default=[],
        )
        tree_views = sum(np.count_nonzero(m[3] > 0.55) > 7500 for m in maps.values())
        ring_ok = len(support) >= 2 or (support and support[0][1] >= 21)
        g = tree(maps, cams) if tree_views >= 2 or not ring_ok else None
        if g is not None and (g.canopy < 0.12 or g.clearance < 0.05 or tree_views < 2):
            # A coloured gift can explain a small part of one mask. Verify
            # such weak fits with independent viewpoints before using them.
            g = None
        from canopy import broad_foreground, complete_silhouette, volume

        silhouettes = maps
        if g is not None:
            g, silhouettes = complete_silhouette(g, maps, usable, cams)
            if g.profile is None:
                g = volume(g, silhouettes, cams)
        if g is None and ring_ok:
            g = Goal("ring", np.median([v[0] for v in support], axis=0))
        if g is None:
            g, silhouettes = broad_foreground(usable, cams)
            if g is not None:
                g = volume(g, silhouettes, cams)
        if self.crown is not None:
            g = self.crown.combine(g, silhouettes, cams)
            from branch_map import remember
            remember(g, silhouettes, cams)
        proposals = []
        levels = np.arange(0.006, 0.204, 0.002)
        masks = {k: instances(m) for k, m in maps.items()}
        faces = {}
        for k in ("wrist", "shoulder_down", "left", "right"):
            if k not in maps:
                continue
            src = cams[k]
            for p, quality, small in masks[k]:
                if small and quality < 0.80:
                    continue
                guess = src.xy(p, 0.045).mean(0)
                if not np.isfinite(guess).all() or np.any(abs(guess) > [1.16, 0.69]):
                    continue
                h, n, conf = height(p, src, maps, cams, levels)
                poly = src.xy(p, h)
                if not np.isfinite(poly).all():
                    continue
                area = cv.contourArea(poly.astype("f"))
                obj = shape(poly, h, conf, n + 1) if n and conf >= 0.102 else None
                if (small or area < 0.00125) and (obj is None or obj.kind != "box" or conf < 0.45):
                    obj = None
                if obj is None and quality >= 0.80 and (small or area > 0.012):
                    if not faces:
                        faces = {
                            j: [f for t, score, _ in items if score >= 0.80 for f in lid_options(t, usable[j])]
                            for j, items in masks.items()
                        }
                    obj = match_lid(lid_options(p, usable[k]), src, cams, faces, levels)
                if obj is None:
                    continue
                if np.any(obj.xy < bounds[:2]) or np.any(obj.xy > bounds[2:]):
                    continue
                proposals.append((k, obj))
        found = consensus(proposals, maps, cams)
        if debug is not None:
            debug.update(maps=maps, cams=cams, proposals=proposals)
        if self.boxes is not None and not (debug and debug.get("defer_boxes")):
            found = self.boxes.measure(found, usable, maps, cams, debug)
        return Observation(found, g, time.monotonic() - st, tuple(maps))
