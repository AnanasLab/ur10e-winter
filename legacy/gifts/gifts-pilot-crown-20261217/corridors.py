"""Alternative corridors for pick, loaded transfer and withdrawal."""

import numpy as np
import time
from geometry import bounds, rot


def escape(obj, goal, route):
    # Measure the available retreat before choosing a side of the crown.
    delta = obj.xy - goal.xy
    radial = delta / max(0.001, np.linalg.norm(delta))
    angle = (0.0, 0.63, -0.63, 0.0, 1.05, -1.05)[(route - 1) % 6]
    d = rot(angle) @ radial
    amount = np.clip(goal.canopy + 0.079 - np.min((obj.poly - goal.xy) @ radial), 0.055, 0.157)
    if route % 3 == 1:
        amount = min(0.070, amount)
    return np.clip(
        d * amount,
        np.minimum(0.0, bounds[:2] + 0.005 - obj.poly.min(0)),
        np.maximum(0.0, bounds[2:] - 0.005 - obj.poly.max(0)),
    )


def via_points(p, dest, goal, route):
    """Alternative arcs outside the crown and a low route beneath the rim."""
    if route % 3 == 1:
        return []
    a, b = p - goal.xy, dest - goal.xy
    radius = goal.canopy + 0.115
    sign = np.copysign(1.0, a[0])
    if a[0] * b[0] >= 0:
        if route % 3 == 2:
            return [goal.xy + [sign * radius, np.clip(0.5 * (a[1] + b[1]), -0.12, 0.24)]]
        return []
    # Above the rail or just inside it. A path is accepted only after
    # checking the swept arm and its full rigid payload.
    y = goal.xy[1] + radius + 0.025 if route % 3 == 2 else min(0.203, goal.xy[1] + radius)
    return [np.array([goal.xy[0] + s * radius, y]) for s in (sign, -sign)]


def search(planner, world, q, w, deadline, iteration):
    from insert import approach, carry, sites, direction
    from packing import source_grips

    goal = world.goal
    order = sorted(world.targets, key=lambda o: (world.penalty(o), -o.height))
    if not order:
        return
    shift = (iteration - 1) % len(order)
    order = order[shift:] + order[:shift]
    # Interleave objects, tilts and bearings. Each retry changes the first
    # object, approach direction, height and angular samples.
    for pass_id in range(3):
        for idx, obj in enumerate(order):
            now = time.monotonic()
            if now >= deadline:
                return
            stop = min(deadline, now + max(0.44, (deadline - now) / (len(order) - idx)))
            route = 1 + (iteration - 1 + pass_id + idx * 2) % 6
            others = [o for o in world.objects if o is not obj]
            gs = list(source_grips(obj, others, True, recess=True))
            if not gs:
                planner.reasons["arc:no-grip"] += 1
                continue
            rolls = (0.67, 0.83, 0.55, 0.35, 0.91, 0.21) if obj.kind == "box" else (0.21, 0.43, 0.08, 0.50)
            if obj.kind == "round":
                rolls = (0.38, 0.21, 0.49, 0.1)
            first = (iteration // 2 + pass_id) % len(rolls)
            pitches = rolls[first:] + rolls[:first]
            if obj.kind == "contour":
                # The planar opening estimate for two opposed tips loses
                # support under an offset. Keep centred contact pairs.
                gs = [g for g in gs if np.linalg.norm(g.offset) < 0.006 or g.recess]
            if not gs:
                continue
            gs = gs[:10]
            offset = (iteration // 3 + pass_id) % len(gs)
            gs = gs[offset:] + gs[:offset]
            starts = {}
            from itertools import product

            for pitch, g, sign in product(pitches, gs, (1, -1) if iteration % 2 else (-1, 1)):
                if time.monotonic() >= stop:
                    break
                if g.recess and pitch > 0.21:
                    continue
                outward = direction(g.yaw - sign * np.pi / 2)
                # Favour a wrist on the side facing away from branches.
                if pass_id == 0 and (obj.xy - goal.xy) @ outward < -0.09:
                    continue
                high = (0.0, 0.34, 0.203)[(route - 1) % 3]
                if not high:
                    high = (
                        g.height
                        + obj.support
                        + np.clip(goal.clearance - obj.height - obj.support - 0.025, 0.021, 0.065)
                    )
                entry = None
                from sidegrip import orientations

                flips = [f for f, _ in orientations(g, q, sign)]
                if (iteration // 3 + idx) % 2:
                    flips.reverse()
                for flip in flips:
                    for detour in (False, True):
                        entry, why = approach(
                            planner.arm,
                            q,
                            w,
                            obj,
                            g,
                            goal,
                            others,
                            pitch,
                            sign,
                            flip,
                            detour,
                            high=high,
                            route=route,
                        )
                        if entry:
                            break
                        planner.reasons["arc:" + why] += 1
                        if "above" not in why:
                            break
                    if entry or time.monotonic() >= stop:
                        break
                if not entry:
                    continue
                key = (tuple(entry.g.offset), g.yaw, entry.g.width, g.extra, sign)
                if key not in starts:
                    pool = sites(
                        obj,
                        entry.g,
                        goal,
                        others,
                        sign,
                        pitch,
                        True,
                        world.bases,
                        route=route,
                        phase=iteration,
                    )
                    starts[key] = sorted(
                        pool, key=lambda x: -x[0] - 0.6 * ((obj.xy - goal.xy) @ direction(x[1]))
                    )
                pool = starts[key]
                if not pool:
                    planner.reasons["arc:no-site"] += 1
                # Avoid spending the budget on adjacent centimetres that
                # require the same elbow pose or the same blocked corridor.
                groups = {}
                for option in pool:
                    drop = option[-1]
                    key = (round(option[1] / 0.41), drop.base)
                    groups.setdefault(key, []).append(option)
                queue = [group[0] for group in groups.values()]
                queue.extend(group[1] for group in groups.values() if len(group) > 1)
                for score, alpha, turn, lead, drop in queue[:14]:
                    if time.monotonic() >= stop:
                        break
                    if world.tried(obj, entry.g, drop) or (g.recess and drop.bottom):
                        continue
                    for finish in (pitch, pitch + 0.14):
                        result, why = carry(
                            entry,
                            obj,
                            drop,
                            turn,
                            lead,
                            goal,
                            others,
                            high=high,
                            release_pitch=finish,
                            level=True,
                            route=route,
                        )
                        if result:
                            result.score = score
                            result.route = route
                            return result
                        planner.reasons["arc:" + why] += 1
                        if "carry:" in why or "lower:" in why:
                            break
