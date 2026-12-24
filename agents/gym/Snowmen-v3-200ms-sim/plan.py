"""Plan one contact, transfer and release. Angular offsets given in degrees."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import islice

import numpy as np
from arm import DEG, Q0, Y, Z, edge, fk, frame, ik, ry, rz, tool
from sorbonne_control.control import Guard, target
from vision import HEIGHT, KEYS, RAD, support


@dataclass
class Move:
    p: object
    goal: np.ndarray
    r: np.ndarray
    w: float
    q: np.ndarray
    cost: float
    insert: bool

    def __repr__(self):
        return f"{self.p} -> {self.goal.round(1)} θ{np.arccos(np.clip(self.r[2, 2], -1, 1)) / DEG:.0f} w{self.w:.1f} c{self.cost:.1f}"


def closed(p, w):
    # The nose or rim can stick out beyond the narrow pad. Approach open to
    # the whole silhouette, close to the round core (actual travel stops at contact).
    return 39.0 if not p.up and p.f in KEYS[2:] else w - 6.5


def staging(p, parts, built, cams):
    # Free space for a roll and a second observation; prefer central, well-seen sites.
    loc = np.array([[x, y] for y in [-98, -12, 92, 155] for x in range(-400, 421, 85)])
    gaps = [np.linalg.norm(loc - p.xy, axis=1) - 40]
    for x in parts:
        if x is not p:
            gaps.append(np.linalg.norm(loc - x.xy, axis=1) - RAD[x.f])
    for x in built:
        gaps.append(np.linalg.norm(loc - x, axis=1) - 105)
    gap = np.min(gaps, axis=0)
    score = (
        np.minimum(145, gap)
        - 0.14 * np.linalg.norm(loc, axis=1)
        - 0.04 * np.linalg.norm(loc - p.xy, axis=1)
    )
    # Rank empty landing sites by visible contrast reserve. Avoid putting a
    # white part in a specular reflection or an already obscured spot.
    if cams:
        ring = np.array([[0, 0], [22, 0], [-22, 0], [0, 22], [0, -22]])
        pts = np.zeros((len(loc), len(ring), 3), "f")
        pts[:, :, :2] = loc[:, None] + ring
        for cam in cams:
            g = cam.grid(pts).mean(2)
            score -= np.maximum(0, (np.percentile(g, 80, axis=1) - 155) * 0.52)
    order = np.argsort(-score)
    return loc[order[gap[order] > 76][:12]]


def options(p, sites, z, relocate, preferred):
    if relocate:
        # A grasp accessible near the guard may not permit a full turn. Move inland.
        for a in range(0, 180, 15):
            for b in [0, -15, 15, -26, 26, -37, 37]:
                for i, xy in enumerate(sites[:4]):
                    for k in [-1, 1]:
                        yield a * DEG, b, a * DEG, 0, k, xy, i * 0.3 + abs(b) * 0.035
        return
    if p.up:
        # Prefer grasping across the two hands/earmuffs; keep pads above the seat.
        angles = (
            # For a torso whose orientation needed the pin test, grip
            # the continuous shell across the front and back, not the
            # protruding handles. A few degrees of yaw can miss one handle.
            ([90] if getattr(p, "pin", False) else [0, 90])
            if p.f == "scarf"
            else [0]
            if p.f == "earmuffs"
            else [0, 30, -30, 60, -60, 90]
        )
        twists = [0]
        if z:
            # Round pin: try facing the same way, but keep the access alternatives.
            turns = (preferred - p.yaw) / DEG
            twists = [*range(-135, 181, 45), (turns + 180) % 360 - 180]
        for a in angles:
            phi = p.yaw + np.pi * 0.5 + a * DEG
            for k in (1, -1):
                for xy in sites[: 1 if z else 5]:
                    # Turn the part about its vertical axis (pin and bore are circular).
                    # Match the pickup tilt so no lateral tilt is introduced at the seat.
                    for twist in twists:
                        for tilt in [0, 12, -12, 21, -21]:
                            cost = abs(tilt) * 0.18 + (a == 90 and p.f == "scarf")
                            if z:
                                miss = abs((twist - turns + 180) % 360 - 180)
                                cost += 0.009 * abs(twist) + min(
                                    5, 0.12 * max(0, miss - 6)
                                )
                            yield phi, tilt, phi + twist * DEG, -tilt, k, xy, cost
        return
    # Tilt within a plane normal to the grasp line. Inversions can rest on
    # their side between two grasps. A shallower release keeps the wrist high.
    inverted = p.theta > 155
    for phi in np.arange(0, 360, 45) * DEG if inverted else [p.phi]:
        for angle in [0, 16, 27, 36, 45, 52, 60, -12]:
            if angle > p.theta - 12 or (inverted and angle < 16):
                continue
            out = np.clip(p.theta - angle - 3, 10, 61)
            for pitch in (out, 42, 27) if out > 52 else [out]:
                if (inverted and angle + pitch < 70) or (
                    pitch != out and p.theta - angle - pitch > 81
                ):
                    continue
                for i, xy in enumerate(sites):
                    az = (
                        [30, -30, 195, 210, 345, 165, 60, -90]
                        if i < 5
                        else [30, -30, 195, 210, 345]
                    )
                    for b in np.array(az) * DEG:
                        if pitch > 45 and np.cos(b) * xy[0] + np.sin(b) * xy[1] < -112:
                            continue
                        cost = (
                            0.14 * i
                            + 0.025 * abs(angle - 23)
                            + 0.03 * max(0, pitch - 50)
                        )
                        cost += 0.4 * max(
                            0, p.theta - angle - pitch - (81 if inverted else 9)
                        )
                        for k in [-1, 1]:
                            yield phi, angle, b, pitch, k, xy, cost


def endpoints(p, sites, z, relocate=False, floor=2.2, preferred=0.0):
    opt = list(options(p, sites, z, relocate, preferred))
    if not opt:
        return
    a, b, u, v, k, xy, cost = [np.array(t) for t in zip(*opt)]
    common = np.where(k[:, None, None] > 0, frame(Y, -Z), frame(-Y, -Z))
    R = rz(a) @ ry(b * DEG) @ common
    T = rz(u) @ ry(-v * DEG) @ common
    if p.retry and not p.up and not relocate:
        # Same extra roll at both contacts preserves the planned object rotation.
        spin = rz(k * [0, 16, -14, 23, -22][min(4, int(p.retry))] * DEG)
        R = R @ spin
        T = T @ spin
    axis = R[:, :, 0] @ p.r
    hi = support("rest_" + p.f, axis)
    lo = support("rest_" + p.f, -axis)
    w = hi + lo
    offset = (hi - lo) * 0.5
    if p.up and p.f in ("hat", "pompom"):
        cost += np.maximum(0, (abs(axis[:, 1]) - 0.35) * 12)
    depth = (
        {"base": 14, "scarf": 12, "earmuffs": 10, "hat": 13, "pompom": 13}[p.f]
        if p.up
        else 14
    )
    if not p.up and p.f in KEYS[2:]:
        offset[:] = 0
        if p.f != "pompom" and (p.f == "hat" or p.theta > 110):
            depth = 10
    if p.up and p.retry:
        cost += 1.8 * (abs(axis[:, 0]) < 0.24)
    low = 13.5 * abs(R[:, 2, 1]) + (w / 2 + 9.5) * abs(R[:, 2, 0])
    d = np.minimum(depth, (p.c[2] - floor - low) / (-R[:, 2, 2]))
    delta = d - edge(np.minimum(w, 46) if not p.up and p.f in KEYS[2:] else w)
    h = HEIGHT[p.f] + z + (3.2 if z else 5.5)
    if not z:
        normal = (T[:, 2:3, :] @ R.transpose(0, 2, 1) @ p.r)[:, 0]
        h = np.maximum(h, support("rest_" + p.f, -normal) + 3.5)
        # Small support polygons: near-vertical releases are much less
        # likely to roll back into the previous pose, especially for hats.
        residual = np.arccos(normal[:, 2].clip(-1, 1)) / DEG
        cost += (0.05 if relocate else 0.19 if p.f in KEYS[2:] else 0.08) * np.maximum(
            0, residual - 9
        )
    goal = np.c_[
        xy,
        np.maximum(
            h,
            max(3.8, floor)
            + 13.5 * abs(T[:, 2, 1])
            + (w / 2 + 9.5) * abs(T[:, 2, 0])
            - d * T[:, 2, 2],
        ),
    ]
    A = tool(p.c + offset[:, None] * R[:, :, 0], R, delta)
    B = tool(goal + offset[:, None] * T[:, :, 0], T, delta)

    # Deduplicate IK queries at common grasp and placement poses.
    def solve(P, r):
        _, j, inv = np.unique(
            np.column_stack((P, r.reshape(len(P), 9))).round(4),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        q = ik(P[j], r[j])
        return q[inv]

    pick = solve(A, R)
    place = solve(B, T)
    valid = np.flatnonzero(np.isfinite(pick + place).all(1) & (d > 5) & (w < 115))

    def dist(x):
        return np.max(abs(x), axis=1)

    cost += 1.3 * (dist(pick - Q0) + dist(place - Q0)) + 1.9 * dist(pick - place)
    for i in valid[np.argsort(cost[valid])]:
        yield cost[i], A[i], B[i], R[i], T[i], w[i], goal[i]


def clear(q, wx, parts, built, pickup=None):
    if not parts and not built:
        return True
    # Swept pad, finger and payload envelope vs. protected stacks and loose parts.
    path = (
        q[:-1, None]
        + np.diff(q, axis=0)[:, None] * np.linspace(0, 1, 13)[None, :, None]
    ).reshape(-1, 6)
    t, r, joints = fk(path, sweep=True)
    ctr = t + r[:, :, 0] * 1.742
    u = r[:, :, 0]
    v = r[:, :, 2]
    y = r[:, :, 1]
    pad = u * (wx * 0.5 + 5)
    outer = u * (wx * 0.5 + 23)
    pts = [
        ctr,
        ctr + pad,
        ctr - pad,
        ctr + pad - 45 * v,
        ctr - pad - 45 * v,
        ctr + outer - 77 * v,
        ctr - outer - 77 * v,
        ctr + outer - 111 * v,
        ctr - outer - 111 * v,
        ctr - 145 * v,
        ctr - 188 * v,
        ctr - 231 * v,
        ctr - 268 * v,
        ctr - 315 * v,
        ctr - 212 * v - 95 * y,
        ctr - 226 * v - 93 * y - 40 * u,
        ctr - 226 * v - 93 * y + 40 * u,
    ]
    # Flange does not locate the first two wrist housings: these can get
    # closer to a neighbouring tower than even the gripper at large tilts.
    radii = [37, 17, 17, 19, 19, 22, 22, 26, 26, 60, 55, 52, 55, 55, 35, 34, 34]
    for i, steps in enumerate([8, 2, 2]):
        for frac in np.arange(1, steps + 1) / steps:
            pts.append(joints[:, i] * (1 - frac) + joints[:, i + 1] * frac)
            radii.append(72 if i == 0 else 66)
    radius = np.tile(radii, len(t))
    pts = np.stack(pts, 1).reshape(-1, 3)
    # Adjacent loose parts can already touch. In a vertical lift the payload
    # starts inside its own footprint; only pads/housings sweep it. Never
    # exempt fingers, other segments of the transfer, or protected stacks.
    loose = [(a.xy, 69, RAD[a.f] + 3) for a in parts]
    for c, h, d in loose + [(a, 151, 43) for a in built]:
        mask = pts[:, 2] < h + radius
        if h == 69 and pickup is not None and np.linalg.norm(c - pickup) < 82:
            in_place = (np.linalg.norm(ctr[:, :2] - pickup, axis=1) < 6) & (
                v[:, 2] < -0.99
            )
            mask[:: len(radii)] &= ~in_place
        low = pts[mask, :2] - c
        if len(low) and np.any((low * low).sum(1) < (radius[mask] + d) ** 2):
            return False
    return True


class Planner:
    def __init__(self):
        self.views = []
        self.floor = 7.5
        self.guard = Guard(self_margin=0.011)
        self.recent = []

    def plan(self, p, parts, built, base=None, relocate=False):
        z = 0 if base is None else 44 if p.f == "scarf" else 86
        sites = staging(p, parts, built, self.views) if not z else [base.xy]
        if not z and len(sites) and self.recent:
            # Do not keep rolling the same part between the same two spots.
            used = (
                np.min(
                    np.linalg.norm(sites[:, None] - np.array(self.recent[-4:]), axis=2),
                    axis=1,
                )
                < 85
            )
            sites = sites[np.argsort(used, kind="stable")]
        if not len(sites):
            return
        avoid = [a for a in parts if a is not p and a is not base]
        candidates = endpoints(
            p, sites, z, relocate, self.floor, base.yaw if z else 0.0
        )
        height = 216 if built else 162

        @lru_cache(None)
        def approach(end, R, w, dz):
            end = np.array(end)
            R = np.array(R).reshape(3, 3)
            q = ik(
                [end + Z * (max(height, end[2] + 85) - end[2]), end + Z * dz, end], R
            )
            if not np.isfinite(q).all() or abs(np.diff(q[:, 5])).max() > 3.5:
                return
            if not clear(q, w + 19, avoid, built, p.xy):
                return
            vs = [target(u, 0.001 * (w + 19)) for u in [Q0, *q]]
            if any(self.guard.path(a, b) for a, b in zip(vs, vs[1:])):
                return
            # Require reserve beyond each fast joint segment for brake onset.
            if any(
                self.guard.path(vs[i], vs[i] + 0.014 * (vs[i] - vs[i - 1]))
                for i in [1, 2]
            ):
                return
            if self.guard.path(target(q[2], 0.001 * closed(p, w)), vs[3]):
                return
            return q

        for cost, a, b, r, t, w, goal in islice(candidates, 1300):
            left = approach(tuple(a), tuple(r.ravel()), w, 42)
            if left is None:
                continue
            right = approach(tuple(b), tuple(t.ravel()), w, 35)
            if right is None or abs(left[0, 5] - right[0, 5]) > 3.5:
                continue
            if self.guard.path(target(left[0], w * 0.001), target(right[0], w * 0.001)):
                continue
            path = np.vstack([Q0, left, left[1::-1], right, right[1::-1], Q0])
            if clear(path, w + 19, avoid, built, p.xy):
                return Move(p, goal, t @ r.T @ p.r, float(w), path, cost, bool(z))
