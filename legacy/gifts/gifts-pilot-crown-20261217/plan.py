"""Jointly select a feasible pick, placement, grasp and return trajectory."""

from dataclasses import dataclass
from collections import Counter
import time
import numpy as np
from arm import Arm, Way, HOME, axis_angle, wrap
from packing import make_sites, area, source_grips, hand_space, Grip, Drop, unlocking
from geometry import rot
from collision import swept_tree, payload_reason, neighbours
from perception import Gift


@dataclass
class Plan:
    obj: Gift
    grip: Grip
    drop: Drop
    steps: list
    expected: np.ndarray
    score: float = 0.0

    side_pitch: float | None = None
    route: int = 0
    method: str = "carry"
    end_pitch: float | None = None
    follow: object = None
    slide_kind: str | None = None

    def summary(self):
        o = self.obj
        return dict(
            uid=o.uid,
            route=self.route,
            method=self.method,
            slide_kind=self.slide_kind,
            release_pitch=self.end_pitch,
            next_method=self.follow.method if self.follow else None,
            next_pitch=self.follow.side_pitch if self.follow else None,
            shape=o.kind,
            src=o.xy,
            size=o.size,
            height=o.height,
            yaw=o.yaw,
            grip=self.grip.yaw,
            aperture=self.grip.width,
            recess=self.grip.recess,
            requested_open=self.grip.open,
            contact_height=self.grip.height,
            side_pitch_deg=self.side_pitch,
            shift=self.grip.offset,
            dest=self.drop.xy,
            expected=self.expected,
            angle=self.drop.yaw,
            z=self.drop.bottom,
            staging=self.drop.staging,
            steps=len(self.steps),
        )


def mm(v):
    return np.round(np.asarray(v) * 1000).astype(int).tolist()


class Motion:
    def __init__(self, arm, q, w, goal):
        self.arm = arm
        self.q = q
        self.w = min(0.14, w)
        self.goal = goal
        self.seq = []
        self.reason = None

    def joint(self, phase, newq, command, nominal=None, hold=0.0):
        if self.reason:
            return
        if nominal is None:
            nominal = command
        if newq is None:
            self.reason = phase + ":ik"
            return
        if not self.arm.clear(self.q, self.w, newq, nominal):
            self.reason = phase + ":" + self.arm.reason
            return
        node = Way(phase, newq, command, nominal, hold)
        self.seq.append(node)
        self.q = newq
        self.w = nominal

    def cart(
        self,
        phase,
        xy,
        z,
        ang,
        aperture,
        command=None,
        *,
        tilt=0.0,
        side=0.0,
        nominal=None,
        hold=0.0,
    ):
        if self.reason:
            return
        nq = self.arm.direct(self.q, aperture, xy, z, ang, tilt, side)
        w = aperture if command is None else command
        self.joint(phase, nq, w, aperture if nominal is None else nominal, hold)

    def trace(self, phase, xy0, xy1, z, ang, delta, grip, held, height2=None):
        if self.reason:
            return
        length = np.linalg.norm(xy1 - xy0)
        n = max(1, int(np.ceil(length / 0.16)), int(np.ceil(abs(delta) / 0.68)))
        z2 = z if height2 is None else height2
        for u in np.arange(1, n + 1) / n:
            self.cart(
                phase,
                xy0 * (1 - u) + xy1 * u,
                z * (1 - u) + z2 * u,
                ang + delta * u,
                grip,
                0.0 if held else grip,
            )
            if self.reason:
                return


def tree_route(p0, p1, goal, radius, detour=False):
    if goal.mode != "tree":
        return []
    d = p1 - p0
    frac = np.clip((goal.xy - p0) @ d / max(1.0e-9, d @ d), 0, 1)
    if np.linalg.norm(p0 + d * frac - goal.xy) > radius and not detour:
        return []
    # Move through the free front corridor if the straight line crosses the crown.
    y = min(0.193, goal.xy[1] + radius + 0.028)
    way = []
    for p in (p0, p1):
        if p[1] > y - 0.02:
            continue
        x = goal.xy[0] + np.copysign(radius, p[0] - goal.xy[0])
        way.append(np.array([x, y]))
    return way


def horizontal(motion, p0, p1, z, a, b, w, held, detour=False):
    pts = [p0, *tree_route(p0, p1, motion.goal, motion.goal.canopy + 0.094, detour), p1]
    diff = b - a
    for i in range(len(pts) - 1):
        motion.trace(
            "carry" if held else "transit",
            pts[i],
            pts[i + 1],
            z,
            a + diff * i / (len(pts) - 1),
            diff / (len(pts) - 1),
            w,
            held,
        )
        if motion.reason:
            return


def points_for_transfer(obj, g, drop):
    delta = wrap(drop.yaw - obj.yaw)
    return obj.xy + g.offset, drop.xy + rot(delta) @ g.offset, delta


def transfer(arm, q, w, obj, g, drop, goal, others, high=0.186, flipped=0, detour=False):
    src, dst, turn = points_for_transfer(obj, g, drop)
    a0 = axis_angle(q)
    a = a0 + wrap(g.yaw - a0) + np.pi * flipped
    b = a + turn
    srcz = obj.support + g.height
    lift = max(
        high,
        srcz + 0.075,
        drop.bottom + 0.121,
        max((o.height + o.support + 0.066 for o in others), default=0.0),
    )
    near = g.width
    width = g.open
    m = Motion(arm, q, w, goal)
    if detour and goal.mode == "tree":
        if drop.base >= 0 and drop.staging:
            from insert import side_path

            for waypoint, h in side_path(goal, src):
                m.cart("approach-side", waypoint, h, a, width)
        else:
            waypoint = goal.xy + np.array([np.copysign(0.30, src[0] - goal.xy[0]), 0.246])
            m.cart("approach-side", waypoint, 0.32, a, width)
    m.cart("above", src, lift, a, width)
    m.cart("approach", src, srcz + 0.044, a, near, width, nominal=width)
    m.cart("pick", src, srcz, a, near, width, nominal=width, hold=0.055)
    if m.reason:
        return None, m.reason
    m.joint("grip", m.q, 0.0, near, 0.11)
    m.cart("lift", src, lift, a, near, 0.0)
    if m.reason:
        return None, m.reason
    horizontal(m, src, dst, lift, a, b, near, True, detour)
    if m.reason:
        return None, m.reason
    release = drop.bottom + g.height + 0.006
    m.cart("lower", dst, release + 0.043, b, near, 0.0)
    m.cart("place", dst, release, b, near, 0.0, hold=0.045)
    m.joint("release", m.q, width, width, 0.08)
    m.cart("withdraw", dst, lift, b, near, width, nominal=width)
    if m.reason:
        return None, m.reason
    final = drop.xy
    if detour and goal.mode == "tree":
        if drop.base >= 0 and drop.staging:
            from insert import side_path

            for waypoint, h in reversed(side_path(goal, dst)):
                m.cart("leave-side", waypoint, h, b, m.w)
        else:
            waypoint = goal.xy + np.array([np.copysign(0.30, dst[0] - goal.xy[0]), 0.246])
            m.cart("leave-side", waypoint, 0.32, b, m.w)
    m.joint("observe", HOME, 0.026, hold=0.11)
    if m.reason:
        return None, m.reason
    collision = payload_reason(obj, m.seq, goal, others)
    if collision:
        return None, collision
    touched = swept_tree(q, min(0.14, w), m.seq, goal)
    if touched:
        return None, "canopy:" + touched
    obstacle = neighbours(q, w, m.seq, others)
    if obstacle:
        return None, obstacle
    return Plan(obj, g, drop, m.seq, final), ""


def candidates(obj, obs, goal, bases, shift=False):
    others = [o for o in obs if o is not obj]
    grasps = list(source_grips(obj, others, shift))
    if not grasps:
        return []
    sites = make_sites(obj, goal, bases, others)
    out = []
    for g in grasps[:8]:
        accepted = 0
        for d in sites:
            src, dst, turn = points_for_transfer(obj, g, d)
            if not hand_space(dst, g.yaw + turn, g.width, g.extra, others, d.bottom):
                continue
            score = g.quality * 4.0 + d.credit - 0.031 * abs(g.yaw)
            out.append((score, g, d))
            accepted += 1
            if accepted >= 14:
                break
    return sorted(out, key=lambda a: -a[0])


def rank_object(o, goal, active):
    a = area(o.poly)
    score = a * 46.0 + (0.13 if o.kind == "box" else 0.0)
    score -= abs(o.height - 0.041) * 3.0
    if goal.mode == "tree":
        score += 0.09 * abs(o.xy[0] - goal.xy[0]) + 0.12 * o.height
        if o.height > 0.063 or o.size[0] > 0.146:
            score += 0.34
    elif o.size[0] > 0.137:
        score += 0.24
    if active:
        near = sum(np.linalg.norm(o.xy - n.xy) < 0.16 for n in active if n is not o)
        score += near * 0.036
    return score


class Planner:
    def __init__(self):
        self.arm = Arm()
        self.reasons = Counter()
        self.allow_slide = self.allow_relay = True
        self.slide_boxes_only = False

    def close(self):
        self.arm.close()

    def choose(self, world, q, w, budget=5.0, explore=False):
        start = time.monotonic()
        self.reasons.clear()
        goal = world.goal
        if goal and goal.mode == "tree":
            from branch_map import refine

            goal.conflicts = []
            goal.tests3d = goal.cleared = 0
            goal.look_at = None
            if explore:
                refine(goal)
            from insert import choose
            from relay import pedestal, lifted
            from slide import slide, bring_to_edge, prefer_slide
            from sidegrip import alternate

            # In mixed layouts keep the most constrained packages first.
            # Choosing an easy box too soon may occupy their only corridor.
            iteration = getattr(self, "round", 1)
            pending = getattr(world, "pending_relay", None)
            if pending and self.allow_relay:
                top = next(
                    (
                        o
                        for o in world.targets
                        if o.uid == pending.obj.uid
                        and np.linalg.norm(o.xy - pending.obj.xy) < 0.024
                    ),
                    None,
                )
                if top and top.uid not in world.hidden:
                    until = start + budget * 0.55
                    if pending.method == "horizontal" and top.support > 0.01:
                        follow = lifted(self, world, q, w, top, until, iteration)
                    elif pending.method == "slide" and self.allow_slide:
                        follow = slide(self, world, q, w, until, focus=top)
                    else:
                        follow = None
                    if follow:
                        return follow
            if explore:
                if self.allow_slide:
                    move = slide(self, world, q, w, start + min(1.45, budget * 0.23))
                    if move:
                        return move
                if self.allow_relay and self.allow_slide and iteration % 3 == 1:
                    move = bring_to_edge(self, world, q, w, start + budget * 0.44)
                    if move:
                        return move
                if self.allow_relay and iteration >= 2 and iteration % 3 == 2:
                    move = pedestal(
                        self,
                        world,
                        q,
                        w,
                        start + budget * 0.53,
                        iteration // 3,
                        preview_seconds=1.4,
                    )
                    if move:
                        return move

            if explore:
                from corridors import search

                if iteration >= 2:
                    if iteration % 3 != 0:
                        route = 1 + (iteration + iteration // 3 - 2) % 6
                        side = alternate(self, world, q, w, start + budget * 0.31, route, iteration)
                        if side:
                            return side
                    until = start + budget * 0.83
                    move = search(self, world, q, w, until, iteration - 1)
                    if move:
                        return move
                budget = max(0.001, start + budget - time.monotonic())
                start = time.monotonic()
            boxes = all(o.kind == "box" for o in world.targets)
            if boxes and not explore:
                side = alternate(self, world, q, w, start + budget * 0.60)
                if side is not None:
                    return prefer_slide(self, world, q, w, side, start + budget)
            remaining = start + budget * (0.38 if explore else 1.0) - time.monotonic()
            best = choose(self, world, q, w, max(remaining, 0.0), diversify=explore)
            if best is not None or not explore:
                if best and not explore:
                    return prefer_slide(self, world, q, w, best, start + budget)
                return best
            if not boxes:
                side = alternate(self, world, q, w, start + budget * 0.61)
                if side is not None:
                    return side
            left = start + budget * (0.69 if boxes else 0.81) - time.monotonic()
            if left > 0.10:
                alt = choose(self, world, q, w, left, oblique=True)
                if alt is not None:
                    return alt
            from staging import regrasp

            return regrasp(self, world, q, w, start + budget)
        objects = world.objects
        bases = world.bases
        active = world.targets
        if not active or not goal:
            return
        from tiers import Tiers

        tiers = Tiers(world)
        unlock = unlocking(active, objects)
        for o in active:
            if world.failures[o.uid] or o.uid in world.hidden:
                unlock[o.uid] = 0.0
        order = sorted(
            active,
            key=lambda o: (
                world.penalty(o) - rank_object(o, goal, active) - unlock[o.uid] - tiers.priority(o)
            ),
        )
        # A long gift can need an offset contact even while other items still
        # have an easy central grip. Try that before using the remaining floor.
        from vacancies import openings

        room = sum(o.support <= 0.012 for o in bases) < 4
        for group in (0, 1, 2):
            for obj, shift in ((o, s) for s in (False, True) for o in order):
                category = (
                    0
                    if unlock[obj.uid]
                    else 1
                    if obj.size[0] > 0.14 and not world.failures[obj.uid]
                    else 2
                )
                if category != group:
                    continue
                if time.monotonic() - start > budget:
                    return
                pool = candidates(obj, objects, goal, bases, shift)
                # If our only upper site belongs to a different present, first
                # search the available floor continuously. The ranking is soft
                # so unreachable reservations never rule out a feasible move.
                if (shift and not pool and len(bases) >= 2) or (
                    not shift
                    and len(bases) >= 3
                    and room
                    and obj.uid not in tiers.pairs
                    and max((s for s, _, d in pool if d.bottom == 0), default=-1.0) < 0.0
                ):
                    others = [o for o in objects if o is not obj]
                    pool.extend(
                        openings(obj, goal, others, min(start + budget, time.monotonic() + 0.45))[
                            :24
                        ]
                    )
                pool.sort(key=lambda opt: -opt[0] - tiers.credit(obj, opt[2]))
                if not pool:
                    self.reasons["no-contact-or-site"] += 1
                    continue
                # Avoid wasting many inverse kinematics queries on the same failed pickup.
                start_fail = set()
                n = 0
                others = [o for o in objects if o is not obj]
                for score, g, d in pool:
                    if time.monotonic() - start > budget:
                        break
                    key = (round(g.yaw, 2), round(g.extra, 3), *mm(g.offset))
                    if key in start_fail or world.tried(obj, g, d):
                        continue
                    opts = [(0, False)]
                    if shift or obj.uid in tiers.reserved or group < 2:
                        # A half turn exchanges the two pads and puts the camera
                        # on the opposite side of the wrist. Try it before giving
                        # away the only floor position for a designated support.
                        turn = -1 if wrap(g.yaw - axis_angle(q)) > 0 else 1
                        opts.extend([(turn, False), (-turn, False)])
                    failures = []
                    for f, detour in opts:
                        plan, why = transfer(
                            self.arm, q, w, obj, g, d, goal, others, flipped=f, detour=detour
                        )
                        if plan is not None:
                            plan.score = score
                            return plan
                        failures.append(why)
                        self.reasons[why] += 1
                    if all(
                        x.startswith(("above:", "pick:", "approach:", "grip:", "lift:"))
                        for x in failures
                    ):
                        start_fail.add(key)
                    n += 1
                    if n >= 36:
                        break
        if time.monotonic() < start + budget:
            from inclined import corner_pick

            return corner_pick(self, world, q, w, start + budget)
