"""Planar contact search, height-aware clearance and support candidates."""

from dataclasses import dataclass
import numpy as np
import cv2 as cv
from geometry import rect, rot, hull, wrap
from perception import poly_sample


@dataclass
class Grip:
    yaw: float
    width: float
    offset: np.ndarray
    quality: float
    extra: float = 0.016
    recess: bool = False
    height: float = 0.041

    @property
    def open(self):
        return min(0.14, self.width + self.extra)


@dataclass
class Drop:
    xy: np.ndarray
    yaw: float
    bottom: float = 0.0
    credit: float = 0.0
    radial: float = None
    base: int = -1
    staging: bool = False


def area(p):
    return abs(cv.contourArea(np.asarray(p, np.float32)))


def overlap(a, b):
    if (a.max(0) < b.min(0)).any() or (b.max(0) < a.min(0)).any():
        return 0.0
    return max(
        0.0, cv.intersectConvexConvex(cv.convexHull(a.astype("f")), cv.convexHull(b.astype("f")))[0]
    )


def directions(obj):
    if obj.kind == "box":
        return [obj.yaw + np.pi / 2, obj.yaw]
    if obj.kind == "round":
        return np.arange(8) * np.pi / 8
    p = hull(obj.poly)
    d = np.roll(p, -1, axis=0) - p
    face = np.arctan2(d[:, 1], d[:, 0]) + np.pi / 2
    return sorted(
        set(
            np.round(
                wrap(
                    np.r_[obj.yaw, obj.yaw + np.pi / 2, face, np.linspace(0, np.pi, 24, endpoint=False)]
                ),
                4,
            )
        )
    )


def balanced_contacts(obj):
    """Seat a concavity against both edges of a pad opposite an outer corner.

    A line through the centre of mass reduces rotation under load. Estimate
    the two contacts along the indentation and the opposing extremum using
    the measured polygon, without a shape library.
    """
    outline = obj.poly - obj.xy
    area0 = area(outline)
    if area0 > 0.89 * area(hull(outline)):
        return []
    path = cv.approxPolyDP(outline.astype("f"), 0.003, True).reshape(-1, 2).astype(float)
    radial = np.linalg.norm(path, axis=1)
    if len(path) < 5:
        return []
    prev = np.roll(path, 1, axis=0) - path
    nxt = np.roll(path, -1, axis=0) - path
    handed = np.sign(cv.contourArea(path.astype("f"), oriented=True))
    inside = handed * (prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0])
    notches = path[(inside > 0.00015) & (radial > 0.012)]
    corners = path[(inside < -0.00018) & (radial > 0.029)]
    selected = []
    for v in notches:
        for u in corners:
            dist = np.linalg.norm(u - v)
            if dist < 0.052:
                continue
            axis = (u - v) / dist
            perp = axis[::-1] * [-1, 1]
            if abs(perp @ u) > 0.009 or axis @ v > -0.01:
                continue
            # Rotate the line a few degrees to equalise the two sides of the notch.
            angles = np.arctan2(axis[1], axis[0]) + np.deg2rad(np.arange(-7, 8))
            axes = np.stack([rot(a) for a in angles])
            points = path @ axes
            lateral = (v + u) * 0.5 @ axes[:, :, 1].T
            dy = np.clip(lateral, -0.005, 0.005)
            points[:, :, 1] -= dy[:, None]
            x, y = points.transpose(2, 0, 1)
            nx, ny = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
            edge = np.where(abs(ny - y) < 1e-8, 1.0, ny - y)

            def crossing(h):
                cross = (y > h) != (ny > h)
                return np.where(cross, x + (h - y) * (nx - x) / edge, 1.0).min(1)

            left = crossing(-0.0135)
            right = crossing(0.0135)
            lo = np.minimum(left, right)
            hi = x.max(1)
            pos = y[np.arange(len(x)), x.argmax(1)]
            w = hi - lo
            err = np.abs(left - right)
            good = (w < 0.131) & (w > 0.045) & (np.abs(pos) < 0.008) & (err < 0.005)
            good &= np.where(abs(y) < 0.0135, x, 1.0).min(1) > lo - 0.0015
            margin = np.maximum(0.0, lo - np.minimum(crossing(-0.018), crossing(0.018)))
            score = 0.081 - 1.25 * abs(dy) - 0.83 * abs(pos) - err * 1.65 - 0.7 * margin
            if not good.any():
                continue
            k = int(np.argmax(np.where(good, score, -1.0)))
            shift = axes[k] @ np.array([0.5 * (lo[k] + hi[k]), dy[k]])
            selected.append(
                Grip(float(wrap(angles[k])), float(w[k] + 0.0015), shift, float(score[k]), 0.019, True)
            )
    return selected


def opposing_faces(obj):
    """Estimate a shared normal for two long, approximately parallel faces.

    A few degrees of error can leave just two diagonal corners in contact.
    Use the whole visible face instead of a single quantised edge direction.
    """
    local = obj.poly - obj.xy
    if area(local) < 0.95 * area(hull(local)):
        return []
    corners = cv.approxPolyDP(local.astype("f"), 0.0032, True).reshape(-1, 2).astype(float)
    edges = np.roll(corners, -1, axis=0) - corners
    good = np.linalg.norm(edges, axis=1) > 0.032
    if good.sum() < 2:
        return []
    angles = np.arctan2(edges[good, 1], edges[good, 0]) + np.pi / 2
    pts = poly_sample(local, 180)
    pairs = []
    for a in angles:
        m = rot(a)
        x, y = (pts @ m).T
        # Look at the two strips facing the fingers.
        strips = [(abs(y) < 0.021) & (sign * x > 0.004) for sign in (-1, 1)]
        if min(mask.sum() for mask in strips) < 14:
            continue
        if any(y[i].min() > -0.013 or y[i].max() < 0.013 for i in strips):
            continue
        lines = [np.polyfit(y[i], x[i], 1) for i in strips]
        slopes = np.array([l[0] for l in lines])
        if abs(slopes).max() > 0.23 or np.ptp(slopes) > 0.135:
            continue
        tilt = np.arctan(np.mean(slopes))
        angle = wrap(a - tilt)
        normal = rot(angle)[:, 0]
        s = pts @ normal
        spread = max(float(s[i].std()) for i in strips)
        if spread > 0.0012:
            continue
        left, right = [np.mean(s[i]) for i in strips]
        width = right - left
        off = (right + left) / 2
        if not 0.032 < width < 0.134 or abs(off) > 0.006:
            continue
        quality = 0.087 - 10.0 * spread - 0.11 * np.ptp(slopes) - abs(off) * 1.5
        pairs.append(Grip(float(angle), float(width), normal * off, float(quality)))
    return pairs


def opposed_tips(obj):
    # On a concave package the centre section may be much narrower than the
    # actual span of the fingers. Seek diameters joining two opposing tips on
    # the convex envelope. A contact pair on the same line resists a yaw torque.
    local = obj.poly - obj.xy
    poly = hull(local)
    if area(local) > 0.91 * area(poly):
        return []
    tips = cv.approxPolyDP(poly.astype("f"), 0.0035, True).reshape(-1, 2)
    result = []
    for i, a in enumerate(tips):
        for b in tips[:i]:
            ab = b - a
            span = float(np.linalg.norm(ab))
            if span < 0.064 or span > 0.134:
                continue
            u = ab / span
            support = local @ u
            err = max(float(a @ u - support.min()), float(support.max() - b @ u))
            if err > 0.003:
                continue
            centre = 0.5 * (a + b)
            score = 0.061 - 0.68 * np.linalg.norm(centre) - 1.6 * err + span * 0.035
            angle = wrap(np.arctan2(u[1], u[0]))
            # Eroded peaks in a segmentation mask have a larger metric error.
            result.append(
                Grip(float(angle), min(0.135, span + 0.003), centre.astype(float), score, 0.016)
            )
    return result


def tilted_grip(obj, g, pitch):
    """Compute the contact span over the strip covered by both tilted pads."""
    if obj.kind != "contour":
        return g
    local = obj.poly - obj.xy
    c = rot(g.yaw)
    pts = (local - g.offset) @ c
    span = min(0.064, max(0.0, obj.height - 0.006))
    half = 0.0135 / np.cos(pitch) + span * 0.5 * np.tan(abs(pitch))
    edge = np.roll(pts, -1, axis=0) - pts
    parts = [pts[np.abs(pts[:, 1]) < half, 0]]
    for limit in (-half, half):
        mask = (pts[:, 1] > limit) != (pts[:, 1] + edge[:, 1] > limit)
        p, d = pts[mask], edge[mask]
        parts.append(p[:, 0] + (limit - p[:, 1]) * d[:, 0] / d[:, 1])
    x = np.concatenate(parts)
    if len(x) < 2:
        return g
    shift = (x.max() + x.min()) * 0.5
    w = max(g.width, float(np.ptp(x)))
    if w > 0.137:
        return None
    return Grip(
        g.yaw,
        w,
        g.offset + shift * c[:, 0],
        g.quality - abs(shift) * 0.78 - (w - g.width) * 1.25,
        g.extra,
        g.recess,
        g.height,
    )


def grips(obj, shift=False, recess=True):
    # A 27 mm long pad only touches the part of each side inside its own footprint.
    u = poly_sample(obj.poly - obj.xy, 180)
    angles = np.array(directions(obj))
    axes = np.stack([rot(a) for a in angles])
    pts = u @ axes
    opts = opposing_faces(obj) + opposed_tips(obj) if obj.kind == "contour" else []
    if recess and obj.kind == "contour":
        opts += balanced_contacts(obj)
    for dy in [0.0, -0.009, 0.009, -0.017, 0.017] if shift else [0.0]:
        mask = np.abs(pts[:, :, 1] - dy) < 0.0135
        lo = np.min(np.where(mask, pts[:, :, 0], 1.0), axis=1)
        hi = np.max(np.where(mask, pts[:, :, 0], -1.0), axis=1)
        for i in range(len(axes)):
            w = hi[i] - lo[i]
            if not 0.025 <= w < 0.136:
                continue
            band = pts[i, mask[i]]
            a = band[band[:, 0] < lo[i] + 0.0025, 1] - dy
            b = band[band[:, 0] > hi[i] - 0.0025, 1] - dy
            if not len(a) or not len(b):
                continue
            mid = (lo[i] + hi[i]) / 2
            off = axes[i] @ np.array([mid, dy])
            # Prefer two opposed, centred, long contact patches.
            good = (
                min(np.ptp(a), np.ptp(b)) * 0.85
                + min(len(a), len(b)) * 0.0006
                - abs(np.mean(a) - np.mean(b)) * 1.2
                - 0.7 * max(abs(np.mean(a)), abs(np.mean(b)))
                - abs(dy) * 0.74
                - abs(mid) * 0.24
                - w * 0.084
            )
            if obj.kind == "box":
                good += 0.009
            if obj.kind == "round":
                good = 0.015 - abs(dy)
            if obj.kind == "contour":
                more = abs(pts[i, :, 1] - dy) < 0.017
                wide = np.ptp(pts[i, more, 0])
                good -= max(0, wide - w - 0.002) * 1.8
            opts.append(Grip(float(wrap(angles[i])), float(w), off, float(good)))
    # Each millimetre lost to the opening limit reduces both tolerance on
    # approach and the room to release. Prefer another face before resorting
    # to a nearly full-span grasp, especially across two diagonal corners.
    for g in opts:
        g.quality -= 8.0 * max(0.0, g.width + g.extra - 0.14)
    result = []
    for g in sorted(opts, key=lambda g: g.quality, reverse=True):
        if all(
            abs(wrap(o.yaw - g.yaw)) > 0.13 or np.linalg.norm(o.offset - g.offset) > 0.006
            for o in result
        ):
            result.append(g)
    return result[:14]


def gap_need(h, extra):
    # Conservative interpolation of the swept finger sections in the calibrated stand model.
    return (
        float(np.interp(1000 * h, [0, 36, 46, 65, 90], [0.008, 0.008, 0.020, 0.029, 0.037]))
        + extra / 2
        + 0.002
    )


def hand_space(pos, a, width, extra, obstacles, z=0.0, margin=0.002):
    c = rot(a)
    for o in obstacles:
        h = o.height + o.support - z
        if h < 0.008 or np.max(abs(pos - o.xy)) > 0.236:
            continue
        xy = (o.poly - pos) @ c
        if xy[:, 1].min() > 0.017 + margin or xy[:, 1].max() < -0.017 - margin:
            continue
        total = gap_need(h, extra) + margin
        if h > 0.130 and np.max(abs(pos - o.xy)) < 0.067:
            return False
        for sign in (-1, 1):
            if (xy[:, 0] * sign).max() < width / 2 - 0.001 - margin:
                continue
            if (xy[:, 0] * sign).min() > width / 2 + total:
                continue
            p = rect(
                np.array([sign * (width / 2 + total / 2 - 0.001), 0]),
                [total + 0.004, 0.033 + 2 * margin],
                0,
            )
            if overlap(p, xy) > 1e-7:
                return False
    return True


def source_grips(obj, others, shift=False, recess=True):
    candidates = grips(obj, shift, recess)
    for extra in [0.016, 0.009]:
        for g in candidates:
            if (
                extra < 0.016
                and g.extra == 0.016
                and hand_space(obj.xy + g.offset, g.yaw, g.width, 0.016, others)
            ):
                continue
            if hand_space(obj.xy + g.offset, g.yaw, g.width, extra, others):
                # Leave room for the inner links above a tall lid. With a
                # tilted wrist and a wide grip their lower edge can be less
                # than 35 mm above the pad centre.
                yield Grip(
                    g.yaw, g.width, g.offset, g.quality, extra, g.recess, max(0.041, obj.height - 0.032)
                )


def support_ok(obj, ang, p, base):
    poly = obj.at(p, ang)
    area0 = area(hull(poly))
    fraction = overlap(poly, base.poly) / max(1e-8, area0)
    edge = cv.pointPolygonTest(base.poly.astype("f"), tuple(p), True)
    return min(fraction, 0.98) if edge > 0.021 and fraction > 0.60 else 0.0


def ring_options(obj, goal, bases, others, angle_hint=0):
    # Four broad support positions keep room to stack, plus free boundary placements.
    # The outermost edge of the physical lip is 200 mm, the inside is 190 mm.
    center = goal.xy
    radius = goal.radius - (0.009 if bases else 0.012)
    offsets = np.array([[x, y] for x in [-0.068, 0.068] for y in [-0.066, 0.066]])
    angles = np.arange(16) * np.pi / 8
    radial = np.stack((np.cos(angles), np.sin(angles)), 1)
    seats = center + np.vstack((offsets, radial * 0.121, radial * 0.095, [[0, 0]]))
    other = [o for o in others if np.linalg.norm(o.xy - center) < 0.39]
    places = []
    for a in [0.0, np.pi / 2, obj.yaw, np.pi / 4, -np.pi / 4]:
        if obj.kind == "round" and a != 0:
            continue
        # Orient non-axis-aligned options toward the nearest free sector.
        if a != obj.yaw:
            a = obj.yaw + wrap(a - obj.yaw)
        shape = obj.at(np.zeros(2), a)
        dist = np.max(np.linalg.norm(seats[:, None] - center + shape[None], axis=2), axis=1)
        ok = dist < radius
        for o in other:
            ok &= np.linalg.norm(seats - o.xy, axis=1) > 0.058
        for i in np.flatnonzero(ok):
            site = seats[i]
            poly = shape + site
            inflated = poly + shape * (
                0.005 / np.maximum(0.025, np.linalg.norm(shape, axis=1, keepdims=True))
            )
            if any(overlap(inflated, o.poly) > 1e-7 for o in other):
                continue
            score = (
                (0.35 if i < 4 else (0.11 if i < 20 else 0.0))
                - 0.06 * abs(wrap(a - obj.yaw))
                - 0.24 * dist[i]
            )
            if i < 4:
                score += 0.075 * abs(np.cos(2 * a))
            score -= 0.28 * np.linalg.norm(site - obj.xy)
            places.append(Drop(site, a, 0, score))
    for b in bases:
        if b.height > 0.095:
            continue
        top = b.support + b.height
        # A third layer is a fallback on a broad, aligned stack. Require the
        # new centre to be supported all the way down, with no tall towers.
        third = b.support > 0.015
        if third and (
            places
            or top + obj.height > 0.145
            or b.kind != "box"
            or b.size[1] < 0.079
            or not any(
                a.kind == "box"
                and a.support < 0.006
                and abs(a.height - b.support) < 0.008
                and np.linalg.norm(a.xy - b.xy) < 0.012
                and support_ok(b, b.yaw, b.xy, a) >= 0.76
                for a in bases
            )
        ):
            continue
        for a in (b.yaw, b.yaw + np.pi / 2, obj.yaw):
            a = obj.yaw + wrap(a - obj.yaw)
            p = b.xy
            poly = obj.at(p, a)
            if np.linalg.norm(poly - center, axis=1).max() > 0.185:
                continue
            f = support_ok(obj, a, p, b)
            if not f or (third and f < 0.73):
                continue
            if any(
                o.uid != b.uid and o.height + o.support > top - 0.003 and overlap(poly, o.poly) > 0
                for o in other
            ):
                continue
            credit = (
                f * 0.56 - 0.33 - 0.07 * abs(wrap(a - obj.yaw)) - (0.16 if b.kind == "contour" else 0.0)
            )
            places.append(Drop(p, a, top, credit - 0.45 * third, base=b.uid))
    return sorted(places, key=lambda p: -p.credit)


def unlocking(active, objects):
    """Prefer clearing the contact faces of items that will need broad floor space."""
    weights = {o.uid: 0.0 for o in active}
    for o in active:
        if o.size[0] < 0.137 and o.height < 0.073:
            continue
        near = [n for n in objects if n is not o and np.linalg.norm(n.xy - o.xy) < 0.245]
        if not near:
            continue
        blocked = []
        for g in grips(o, True):
            hit = [n.uid for n in near if not hand_space(o.xy + g.offset, g.yaw, g.width, 0.009, [n])]
            if not hit:
                blocked = []
                break
            blocked.append(tuple(sorted(hit)))
        if not blocked:
            continue
        minimum = min(map(len, blocked))
        best = {i for b in blocked if len(b) == minimum for i in b}
        for i in best:
            if i in weights:
                weights[i] += 0.83 / max(1, len(best))
    return weights


make_sites = ring_options
