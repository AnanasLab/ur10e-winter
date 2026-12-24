"""Regrasp on a visible support with a follow-up transfer planned in advance."""

from dataclasses import replace
import time
import numpy as np
from geometry import rot, wrap
from packing import Drop, source_grips, grips, support_ok, hand_space, overlap
from arm import HOME
from plan import transfer
from insert import approach, carry, sites
from sidegrip import orientations, envelope


def lifted(p, world, q, w, obj, deadline, phase=0):
    goal = world.goal
    others = [b for b in world.objects if b.uid != obj.uid]
    contacts = grips(obj, False)
    for degrees in (90, 86, 82, 78):
        tilt = np.deg2rad(degrees)
        for g0 in contacts[:2]:
            for sign in (1, -1):
                for flip, roll in sorted(orientations(g0, q, sign), key=lambda f: f[1]):
                    if time.monotonic() >= deadline:
                        return
                    _, floor = envelope(
                        round(g0.width * 1000), round(g0.open * 1000), roll, degrees
                    )
                    # The thick wrist is outside the support. Fingertips must
                    # still clear its lid, including the opening before closure.
                    z = max(0.023, obj.height * 0.52, floor + 0.005 - obj.support)
                    if z > obj.height + 0.003:
                        continue
                    g = replace(g0, height=z)
                    high = max(0.104, obj.support + z + 0.032)
                    entry = None
                    for detour in (False, True):
                        entry, why = approach(
                            p.arm,
                            q,
                            w,
                            obj,
                            g,
                            goal,
                            others,
                            tilt,
                            sign,
                            flip,
                            detour,
                            high=high,
                            centered=True,
                        )
                        if entry:
                            break
                        p.reasons["raised:" + why] += 1
                        if "above" not in why:
                            break
                    if not entry:
                        continue
                    p.reasons["raised:reachable"] += 1
                    pool = sites(
                        obj, g, goal, others, sign, tilt, True, world.bases, route=1, phase=phase
                    )
                    pool.sort(
                        key=lambda t: abs(t[2]) + 0.3 * t[4].bottom + 0.55 * abs(np.sin(t[1]))
                    )
                    for _, a, turn, lead, d in pool[:18]:
                        if time.monotonic() >= deadline:
                            return
                        if world.tried(obj, g, d):
                            continue
                        for finish in dict.fromkeys(
                            [min(tilt, np.deg2rad(72)), min(tilt, np.deg2rad(80)), tilt]
                        ):
                            plan, why = carry(
                                entry,
                                obj,
                                d,
                                turn,
                                min(lead, 0.051),
                                goal,
                                others,
                                high=high,
                                release_pitch=finish,
                                level=True,
                                route=1,
                            )
                            if plan is not None:
                                plan.method = "horizontal"
                                plan.side_pitch = degrees
                                plan.end_pitch = float(np.rad2deg(finish))
                                return plan
                            p.reasons["raised:" + why] += 1
                            if "neighbor" in why:
                                break


def pedestal(planner, world, q, w, deadline, phase=0, *, preview_seconds=0.46):
    goal = world.goal
    if not goal or goal.mode != "tree":
        return
    pairs = []
    for obj in world.targets:
        if (
            obj.kind != "box"
            or obj.support > 0.004
            or world.regrips[obj.uid]
            or obj.uid in world.hidden
        ):
            continue
        others = [b for b in world.objects if b.uid != obj.uid]
        gs = list(source_grips(obj, others, False))
        if not gs:
            continue
        for base in others:
            if base.kind != "box" or base.support > 0.004 or base.uid in world.hidden:
                continue
            radius = np.linalg.norm(base.xy - goal.xy)
            if radius < goal.canopy + 0.042 or min(base.size) < 0.045 or base.height < 0.026:
                continue
            if any(
                b is not base and b.support > 0.008 and overlap(base.poly, b.poly) > 0
                for b in others
            ):
                continue
            score = (
                abs(abs(base.xy[0]) - 0.345)
                + 0.8 * abs(base.xy[1])
                + 0.5 * np.linalg.norm(obj.xy - base.xy)
            )
            pairs.append((score, obj, gs, base, others))
    from copy import copy

    pairs.sort(key=lambda x: x[0])
    if not pairs:
        return
    k = phase % len(pairs)
    pairs = pairs[k:] + pairs[:k]
    for rotation in (0.0, np.pi / 2, 0.39, -0.39, 0.79, -0.79):
        for _, obj, gs, base, others in pairs:
            if time.monotonic() >= deadline:
                return
            yaw = wrap(base.yaw + rotation)
            xy = base.xy
            poly = obj.at(xy, yaw)
            if support_ok(obj, yaw, xy, base) < 0.69:
                continue
            if any(
                b is not base
                and b.height + b.support > base.height - 0.005
                and overlap(xy + 1.12 * (poly - xy), b.poly) > 0
                for b in others
            ):
                continue
            drop = Drop(xy, yaw, base.height, base=base.uid, staging=True)
            after = replace(obj, xy=xy, poly=poly, yaw=yaw, support=base.height)
            first = None
            for g in gs[:2]:
                turn = wrap(yaw - obj.yaw)
                if world.tried(obj, g, drop) or not hand_space(
                    xy + rot(turn) @ g.offset, g.yaw + turn, g.width, g.extra, others, base.height
                ):
                    continue
                for detour in (False, True):
                    first, why = transfer(
                        planner.arm,
                        q,
                        w,
                        obj,
                        g,
                        replace(drop, yaw=obj.yaw + turn),
                        goal,
                        others,
                        high=0.235,
                        detour=detour,
                    )
                    if first:
                        break
                    planner.reasons["pedestal:" + why] += 1
                if first:
                    break
            if not first:
                continue
            planner.reasons["pedestal:reachable"] += 1
            preview = copy(world)
            preview.objects = others + [after]
            preview.failed_grips = {}
            preview.failed_routes = {}
            follow = lifted(
                planner,
                preview,
                HOME,
                first.grip.open,
                after,
                min(deadline, time.monotonic() + preview_seconds),
                phase,
            )
            if follow:
                first.follow = follow
                first.method = "pedestal"
                return first
