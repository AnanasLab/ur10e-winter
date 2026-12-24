"""Swept arm and payload checks independent of the scoring engine."""

import numpy as np
from arm import clouds, samples, INV, fast
from geometry import bounds
from branch_map import filter_hits
from packing import overlap


def hit_tree(points, goal, padding=0.011):
    if goal is None or goal.mode != "tree" or not len(points):
        return False
    xyz = points.reshape(-1, 3)
    forward = xyz[:, 2] < 0.746
    d = xyz[:, :2] - goal.xy
    near = forward & (np.sum(d * d, axis=1) < (goal.canopy + 0.06 + padding) ** 2)
    if not near.any():
        return False
    d = d[near]
    z = xyz[near, 2]
    if goal.profile is None:
        r = np.where(z < goal.clearance - 0.01, 0.075, goal.canopy)
    else:
        k = np.rint(np.arctan2(d[:, 1], d[:, 0]) * (24 / np.pi)).astype(int) % 48
        j = np.clip(np.rint(100 * z).astype(int), 0, len(goal.profile) - 1)
        # Oblique views also see branches in front of empty space under
        # the canopy. Intersect their hull with the measured lower rim.
        r = np.where(z < goal.clearance - 0.018, 0.075, goal.profile[j, k])
    blocked = np.linalg.norm(d, axis=1) < r + padding
    return bool(blocked.any() and filter_hits(goal, xyz[near], blocked, padding).any())


def swept_tree(q, w, sequence, goal):
    if goal.mode != "tree":
        return ""
    xx = []
    phases = []
    x = np.r_[q, w]
    for b in sequence:
        end = np.r_[b.q, b.nominal]
        part = samples(x, end, 0.026)
        xx.extend(part)
        phases.extend([b.phase] * len(part))
        x = end
    if not xx:
        return ""
    poses = np.array(xx)
    for name, p in clouds(poses[:, :6], poses[:, 6]):
        if hit_tree(p, goal):
            for phase in dict.fromkeys(phases):
                if hit_tree(p[np.array(phases) == phase], goal):
                    return phase + ":" + name
    return ""


def payload_reason(obj, sequence, goal, others, slack=0.006):
    """Evaluate the actual rigid transform of the package between contact and release.

    A clear wrist does not imply a clear load, e.g. at the lower edge of a canopy.
    Perimeter samples, face centres and the inner region follow FK on each segment.
    """
    from sorbonne.model import fk
    from perception import poly_sample

    active = False
    parts = []
    names = []
    for node in sequence:
        if node.phase == "grip":
            active = True
            prev = node.q
        elif node.phase == "release":
            break
        elif active:
            dq = samples(prev, node.q, 0.020)
            parts.append(dq)
            names.extend([node.phase] * len(dq))
            prev = node.q
    if not parts:
        return ""
    q = np.concatenate(parts)
    grip = next(node for node in sequence if node.phase == "grip")
    tcp0 = INV @ fast(grip.q)[0]
    tcp = INV @ fk(q, np.zeros(len(q)))["tcp"]
    delta = tcp @ np.linalg.inv(tcp0)
    boundary = poly_sample(obj.poly, 32)
    outline = np.vstack([obj.poly, boundary, obj.xy])
    # Each transform maps a point from its measured initial position to the carried pose.
    corners = np.c_[outline, np.full(len(outline), obj.support)]
    p = corners @ delta[:, :3, :3].transpose(0, 2, 1) + delta[:, None, :3, 3]
    rise = delta[:, None, :3, 2] * obj.height
    v = np.concatenate([p, p + rise * 0.5, p + rise], axis=1)
    xy = v[:, :, :2]
    z = v[:, :, 2]
    low = z.min(1)

    def phase(bad):
        return names[np.flatnonzero(bad)[0]]

    if np.min(low) < -0.002:
        return phase(low < -0.002) + ":payload-table"
    # Walls lean outward from their feet. Do not penalize a measured close starting pose.
    extension = np.maximum(0.0, z[:, :, None]) * (1.0 / np.sqrt(35.0))
    out = ((xy < bounds[:2] - 0.0003 - extension) | (xy > bounds[2:] + 0.0003 + extension)).any(axis=(1, 2))
    # A wall may obscure a corner, making a fitted box extend a few mm
    # outside the usable rectangle. Lifting straight away cannot deepen that
    # initial apparent intersection.
    if out.any():
        start_lo = np.minimum(bounds[:2], obj.poly.min(0))
        start_hi = np.maximum(bounds[2:], obj.poly.max(0))
        sep = ((xy < start_lo - 0.0003 - extension) | (xy > start_hi + 0.0003 + extension)).any(axis=(1, 2))
        out &= (np.asarray(names) != "lift") | sep
    out &= low < 0.212
    if out.any():
        return phase(out) + ":payload-wall"
    if goal.mode == "tree":
        dist = xy - goal.xy
        r2 = (dist * dist).sum(2)
        ix = r2 < (goal.canopy + 0.055) ** 2
        if ix.any():
            # A top-down silhouette fills the space under branches by projection.
            # Use the height of the lower rim from side views to carve that cavity.
            H = goal.clearance - 0.012
            close = ix & (z >= H)
            if goal.profile is None:
                blocked = close & (r2 < (goal.canopy + 0.012) ** 2)
            else:
                where = np.nonzero(close)
                dr = dist[where]
                k = np.rint(np.arctan2(dr[:, 1], dr[:, 0]) * (24 / np.pi)).astype(int) % 48
                j = np.clip(np.rint(100 * z[where]).astype(int), 0, len(goal.profile) - 1)
                limit = np.maximum(goal.profile[j, k], 0.063) + 0.012
                blocked = np.zeros_like(ix)
                blocked[where] = r2[where] < limit * limit
            if blocked.any():
                blocked = filter_hits(goal, v.reshape(-1, 3), blocked.ravel(), 0.012).reshape(ix.shape)
            blocked |= r2 < 0.087**2
            if blocked.any():
                return phase(blocked.any(1)) + ":payload-tree"
    # Test only projections that can overlap vertically. A landing on a known
    # support has a small positive release gap and is compatible with this test.
    lo = xy.min(1)
    hi = xy.max(1)
    mx = z.max(1)
    for o in others:
        near = (low < o.height + o.support + 0.002) & (mx > o.support + 0.002)
        near &= ((lo < o.poly.max(0) + 0.002) & (hi > o.poly.min(0) - 0.002)).all(1)
        for j in np.flatnonzero(near):
            if overlap(xy[j], o.poly) > 1.0e-6:
                return names[j] + ":payload-neighbor"
    return ""


def slice_below(points, z):
    """Clip a convex link's point cloud to the upper surface of a neighbour."""
    mask = points[:, 2] <= z
    if mask.all():
        return points[:, :2]
    if not mask.any():
        return np.empty((0, 2))
    a = points[mask, None, :]
    b = points[None, ~mask, :]
    t = (z - a[:, :, 2]) / (b[:, :, 2] - a[:, :, 2])
    xy = a[:, :, :2] + t[:, :, None] * (b[:, :, :2] - a[:, :, :2])
    return np.vstack([a[:, 0, :2], xy.reshape(-1, 2)])


def neighbours(q, w, sequence, others, margin=0.0015):
    """Test the moving fingers and the rest of the hand, including withdrawal.

    Keep low shapes under a tilted finger where there is actual vertical room.
    Test each finger independently, leaving the opening free.
    """
    if not others or not sequence:
        return ""
    import cv2 as cv

    poses = []
    names = []
    start = np.r_[q, min(w, 0.14)]
    for node in sequence:
        end = np.r_[node.q, node.nominal]
        batch = samples(start, end, 0.017)
        if abs(end[6] - start[6]) > 0.01:
            n = max(len(batch), int(np.ceil(abs(end[6] - start[6]) / 0.005)))
            batch = np.linspace(start, end, n + 1)[1:]
        poses.append(batch)
        names.extend([node.phase] * len(batch))
        start = end
    path = np.concatenate(poses, axis=0)
    roof = max(o.height + o.support for o in others) + margin
    obstacles = []
    for o in others:
        p = o.poly - o.xy
        inflate = o.xy + p * (1 + margin / np.maximum(0.01, np.linalg.norm(p, axis=1, keepdims=True)))
        obs = cv.convexHull(inflate.astype("f")).reshape(-1, 2)
        obstacles.append((o.support + o.height + margin, o.support, obs.min(0), obs.max(0), obs))
    for name, v in clouds(path[:, :6], path[:, 6]):
        bottom = v[:, :, 2].min(axis=1)
        if bottom.min() > roof:
            continue
        lo = v[:, :, :2].min(1)
        hi = v[:, :, :2].max(1)
        top = v[:, :, 2].max(axis=1)
        for z, support, lower, upper, poly in obstacles:
            near = (bottom < z) & (top > support) & (lo < upper).all(1) & (hi > lower).all(1)
            for j in np.flatnonzero(near):
                clip = slice_below(v[j], z)
                if len(clip) < 3:
                    continue
                link = cv.convexHull(np.ascontiguousarray(clip, dtype="f"))
                if len(link) > 2 and cv.intersectConvexConvex(link, poly)[0] > 1.0e-7:
                    return names[j] + ":neighbour:" + name
    return ""
