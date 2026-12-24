"""Use a free patch to regrasp if a direct tilted pick is not possible."""
import time
import numpy as np
from motion import TABLE, Z, blocked, fk, grasp, ik, offset, rest, safe, valid
from vision import direction
from magnets import slant

INSPECT = np.array([1.96, -1.35, 2.21, 0.34, 2.78, 1.19])
EAST = np.array([0.77, -2.30, 2.59, 0.06, 1.18, 5.15])
NORTH = np.array([-0.29, -1.26, 2.57, 0.15, 0.11, 5.91])
# The normal to the rocking axis is estimated from the table tilt.
AZ = np.arctan2(TABLE[2, 1], TABLE[2, 0])


def clearance(p, others, d=None):
    if not len(others):
        return 0.25
    diff = np.array(others) - p
    if d is not None:
        diff -= np.clip(diff @ d, 0, 0.076)[:, None] * d
    return np.min(np.linalg.norm(diff[:, :2], axis=1) - np.array(others)[:, 2] - p[2])


def stations(p, others, plan):
    rad = p[2]
    axis = fk(plan[0][-1])[0][0, :, 0]
    y = min(0.205, 0.251 - rad, 0.235 - (rad + 0.024) * abs(axis[1]))
    pts = [np.array([x, y, rad]) for x in np.linspace(0.24, 0.54, 17)]
    def quality(q):
        space = min(clearance(q, others, direction(AZ)), 0.133)
        return space - 0.34 * abs(q[0] - 0.39)
    # Reserve room for the open pads during the second approach too.
    v = min(0.14, rad * 2 + 0.047)
    for q in sorted(pts, key=quality, reverse=True):
        if clearance(q, others, direction(AZ)) < 0.035:
            continue
        if finger_space(q, others, direction(AZ), v, 0.078):
            yield q


def finger_space(p, others, d, v, reach):
    # Top view of both fingers from pre-open to closed. A neighbour
    # between the tips is not necessarily in a pad's swept rectangle.
    if not len(others):
        return True
    dp = np.array(others) - p
    x = abs(dp @ np.cross(Z, d))
    y = dp @ d
    dx = np.maximum(0, np.maximum(p[2] - 0.002 - x, x - v / 2 - 0.016))
    dy = np.maximum(0, np.maximum(-0.021 - y, y - 0.021 - reach))
    return np.all(np.hypot(dx, dy) > np.array(others)[:, 2] + 0.006)


def centre_offset(w):
    # Stay away from the table even for a missed pick with fully closed
    # fingers. Small balls use the distal end of the 65 mm pads.
    return offset(w) + Z * max(0.017, 0.026 - 0.75 * (w - 0.045))


def grab(q0, p, a, span, transfer=False, others=()):
    # Carry upright without rotating the tool, then set the sphere down
    # in the area admitting a second, highly inclined grasp.
    rad = p[2]
    w = 2 * rad
    v = min(0.14, w + max(0.029, 2 * span + 0.018))
    g = centre_offset(w)
    b0 = 180 - np.rad2deg(slant(rad))
    if transfer:
        opts = [(a + np.deg2rad(t), b0 + k) for t in (0, 30, -30, 58, -58, 86) for k in (0, 12, 24)]
    else:
        # Allow a small off-axis pinch, measured and compensated in hand.
        opts = [(a + da, b) for da in (0, -0.135, 0.135) for b in (73, 77, 69, 81)]
    axis, b = np.array(opts).T
    alpha = np.deg2rad(b0 - b)[:, None]
    d = direction(axis)
    R = grasp((1 if not transfer else -1) * np.cross(Z, d), -np.cos(alpha) * Z - np.sin(alpha) * d)
    pos = (p - R @ g)[:, None] + np.array([0.155, 0.052, 0.018, 0])[:, None] * Z
    Q = ik(pos.reshape(-1, 3), np.repeat(R, 4, 0)).reshape(-1, 4, 6)
    started = time.monotonic()
    for i in np.flatnonzero(valid(Q).all(1)):
        # Many feasible pinches have no exit past the camera plate. Split
        # continuous path checks across observations while still at home.
        if time.monotonic() - started > 0.045:
            yield q0, 0.075
            started = time.monotonic()
        q = Q[i]
        if abs(q[0, 5] - q[-1, 5]) > 0.9:
            continue
        if not finger_space(p, others, d[i], v, 0.078 if not transfer else 0.032 * abs(np.sin(alpha[i, 0]))):
            continue
        if blocked(q[-1], v, q[-1], 0.0):
            continue
        if not safe([*q, q[-1], *q[-2::-1]], [v] * 4 + [w] * 4):
            continue
        if blocked(q0, v, q[0], v):
            continue
        if not transfer and blocked(q[0], w, INSPECT, w):
            continue
        return q, v, g, b[i]


def drop(p, w, plan):
    # Test the route at the actual width on each leg.
    q, _, g, _ = plan
    R = fk(q[-1])[0][0, :, :3]
    dest = ik(p + 0.00045 * Z - R @ g + np.array([0.155, 0.052, 0.018, 0])[:, None] * Z, R)
    v = w + 0.025
    if safe([q[0], *dest, *dest[::-1], rest], [w] * 5 + [v] * 5):
        return dest


def cap(w, b, g):
    beta = np.deg2rad(b)
    return g + (w / 2 + 0.00788) * np.array([0, np.sin(beta), -np.cos(beta)])


def bearing(cup, top):
    x, y, _ = cup - top
    return (np.rad2deg(np.arctan2(y, x)) + 30) % 360 - 30


def candidates(cups, top, w, far):
    for cup, confidence in cups:
        phi = bearing(cup, top)
        if far != (phi > 73):
            continue
        # Place behind a neighbour before closing off its approach lane.
        outer = phi > 155
        low = cup[2] < 0.18 and phi > 50
        if outer and cup[2] < 0.35 and w > 0.075:
            continue
        if low:
            angles = [4, 2, 0, -2, -4]
        elif outer:
            angles = [100, 98, 96, 94, 92, 90]
        else:
            angles = range(94, 117, 4) if far else range(6, 39, 4)
        for yaw in angles:
            for b in [69, 65, 73, 61, 77, 57]:
                c = abs(b - 69) * 0.045 - min(confidence, 2) * 0.20 - 1.42 * cup[2]
                c += abs(phi - yaw) * 0.009 + abs(yaw - (102 if far else 18)) * 0.025
                if confidence > 0 and (outer or low):
                    c -= 2.2
                if confidence > 0 and outer and cup[2] < 0.35:
                    c -= 1.0
                yield c, *cup, yaw, b, 24.0 if outer else 0.0, float(low)


def contact(q0, cups, top, w, eye):
    # Batch IK before calling the more expensive continuous guard.
    v = w + 0.025
    far = bearing(cups[0][0], top) > 73
    via = [EAST, NORTH] if far else []
    if far and (not safe([q0, *via], [w] * 3) or not safe([*via[::-1], rest], [v] * 3)):
        return
    yield q0, 0
    rows = list(candidates(cups, top, w, far))
    if not rows:
        return
    cost, x, y, z, yaw, b, skew, low = np.array(rows).T
    beta = np.deg2rad(b)[:, None]
    u = direction(np.deg2rad(yaw))
    d = direction(np.deg2rad(yaw + skew))
    R = grasp(-np.cross(Z, u), -np.cos(beta) * Z - np.sin(beta) * u)
    # Large spheres have little magnetic capture range. Aim flush,
    # keeping a small standoff for the lighter, more mobile ones.
    gap = np.clip((0.075 - w) * 0.025, 0, 0.00075)
    pts = np.stack([x, y, z], 1)
    end = pts - R @ eye - Z * gap
    Q = ik(np.vstack([end, end + d * 0.125]), np.vstack([R, R])).reshape(2, -1, 6)
    good = valid(Q).all(0) & (np.max(abs(Q[0] - Q[1]), 1) < 2.2)
    cost += np.max(abs(Q[1] - (NORTH if far else q0)), axis=1) * 0.34
    if far:
        # Prefer shorter wrist rotations on the last leg; avoid turning
        # the hand over in the vicinity of the lower branches.
        cost += np.maximum(0, abs(Q[1, :, 5] - NORTH[5]) - 1.3) * 1.5
    started = time.monotonic()
    for i in np.argsort(cost):
        if not good[i]:
            continue
        if time.monotonic() - started > 0.048:
            yield q0, 0
            started = time.monotonic()
        bridge = [rest] if low[i] else via
        start = bridge[-1] if bridge else q0
        back = bridge[-1] if bridge else rest
        q = Q[0, i]
        # Do not screen an imaginary straight approach: the actual arch
        # around obstacles is tested segment by segment in dock().
        if blocked(q, w, q, v):
            continue
        if low[i] and blocked(q0, w, rest, w):
            continue
        path = dock(start, end[i], u[i], d[i], R[i], w)
        if path is not None and not blocked(path[-1], v, back, v):
            return pts[i], bridge, path


def dock(q0, dest, u, d, R, w):
    # Clear the sphere axially before veering away from an occupied lane.
    dist = np.array([0.125, 0.064, 0.027, 0.006, 0, 0, 0.012, 0.05, 0.09, 0.125])[:, None]
    shift = np.clip((dist - 0.045) / 0.080, 0, 1) * 0.125
    z = np.array([0, -0.008, -0.009, -0.008, -0.005, 0, -0.002, -0.004, -0.003, 0])[:, None]
    # Guard covers the hand, not the payload. Account for both the floor
    # and the transparent rear wall (208 mm above the table).
    route = dest + dist * u + shift * (d - u) + z * Z
    centre = route[0] + R @ centre_offset(w)
    if centre[2] < 0.125:
        # Carry over the remaining balls. Lower before reaching the cup;
        # also clear the table on departure with both pads spread apart.
        rise = max(0, 0.131 + w / 2 - centre[2])
        route[:, 2] += rise * np.array([1.0, 0.50, 0, 0, 0, 0, 0, 0.28, 0.80, 1.0])
    if centre[1] > 0.295 - w / 2:
        rise = max(0, 0.208 + w / 2 + 0.043 - centre[2])
        route[:2, 2] += rise * np.array([1.0, 0.45])
    q = ik(route, R)
    v = w + 0.025
    path = [*q[:6], *q[5:]]
    if np.max(abs(np.diff(q, axis=0))) < 1.6 and safe([q0, *path], [w] * 7 + [v] * 5):
        return path


def correct(path, delta, w, back):
    # The hand stays parallel through approach and release. Transition
    # to the new estimate while still clear of the branch.
    if not 0.0025 < np.linalg.norm(delta) < 0.026:
        return
    T = fk(path[2:-1])[0]
    Q = ik(T[:, :, 3] + T[:, :, :3] @ delta, T[:, :, :3])
    v = w + 0.025
    updated = [*path[:2], *Q, path[-1], back]
    if safe(updated, [w] * 6 + [v] * 6):
        path[2:-1] = Q
