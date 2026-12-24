"""Place-first search with measured tool geometry, fixed pitch and contact height."""

from dataclasses import replace
from functools import lru_cache
from itertools import zip_longest
import time

import cv2 as cv
import numpy as np
from arm import HOME, INV, axis_angle, clouds, fast, pose
from collision import hit_tree
from geometry import rot, wrap, bounds
from packing import source_grips, tilted_grip, hand_space
from insert import approach, carry, sites


# At zero pitch, local +X points from the target towards the wrist,
# +Z is up. The TCP stays fixed as the two pads open and close.
@lru_cache(maxsize=512)
def tool(width_mm, open_mm, roll):
    # The driver may close another 18 mm when the box is absent.
    widths = np.array([width_mm, max(3, width_mm - 19), open_mm]) * 0.001
    tcp = INV @ fast(HOME)[0]
    frame = INV @ pose([0.0, 0.0], 0.0, roll * np.pi / 2, widths[0]) @ np.linalg.inv(tcp)
    chunks = []
    for name, points in clouds(np.tile(HOME, (len(widths), 1)), widths):
        if name.startswith(("left_", "right_", "robotiq_", "tool0", "wrist_3_link")):
            chunks.append(points.reshape(-1, 3) @ frame[:3, :3].T + frame[:3, 3])
    return np.vstack(chunks)


@lru_cache(maxsize=2048)
def envelope(width_mm, open_mm, roll, degrees):
    tilt = np.deg2rad(degrees)
    c, s = np.cos(tilt), np.sin(tilt)
    xyz = np.einsum(
        "ij,jk->ik", tool(width_mm, open_mm, roll), np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    )
    return xyz, -xyz[:, 2].min()


def heights(h, minimum, extent, angle):
    # Clip a 27 x 65 mm pad to the side face in its own plane. The
    # clipped patch must retain both surface area and vertical span.
    side = np.array([[-extent, 0], [extent, 0], [extent, h], [-extent, h]], np.float32) * 1000
    pad = np.array([[-13.5, -32.5], [13.5, -32.5], [13.5, 32.5], [-13.5, 32.5]]) @ rot(-angle).T
    mid = 0.5 * h
    previous = -1.0
    for z in (max(mid, minimum), max(0.78 * h, minimum + 0.006)):
        if z > h + 0.010 or z - previous < 0.004:
            continue
        area, contact = cv.intersectConvexConvex(side, (pad + [0.0, 1000 * z]).astype("f"))
        if area < 290 or contact is None:
            continue
        if np.ptp(contact[:, :, 1]) < min(12.0, h * 650):
            continue
        yield z
        previous = z


def orientations(g, q, sign):
    side = g.yaw - sign * np.pi / 2
    a0 = axis_angle(q)
    a = a0 + wrap(g.yaw - a0)
    for flip in (0, -1 if a > a0 else 1):
        roll = 1 if np.sin(a + flip * np.pi - side) > 0 else -1
        yield flip, roll


def contacts_for(world, obj, q, others, margin, deadline):
    goal = world.goal
    choices = []
    for grip in source_grips(obj, others, True, recess=False):
        for sign in (1, -1):
            side = grip.yaw - sign * np.pi / 2
            axis = np.array([np.cos(side), np.sin(side)])
            outward = axis @ grip.offset
            if outward < -0.004:
                continue
            wrist = obj.xy + 0.19 * axis
            rail = np.minimum(wrist - bounds[:2], bounds[2:] - wrist).min()
            crown = np.linalg.norm(wrist - goal.xy) - goal.canopy
            priority = (
                grip.quality - np.linalg.norm(grip.offset) + min(0.0, rail - 0.04) + min(0.0, crown - 0.04)
            )
            choices.append((priority, grip, sign, axis))
    diverse = []
    for priority, g, sign, axis in sorted(choices, key=lambda row: -row[0]):
        if any(d @ axis > 0.986 for _, _, d in diverse):
            continue
        diverse.append((g, sign, axis))
    for degrees in (60, 50, 66, 42, 73, 81, 85):
        pitch = np.deg2rad(degrees)
        variants = []
        for grip, sign, axis in diverse[:8]:
            if time.monotonic() >= deadline:
                return
            extent = min(np.max(t * ((obj.poly - obj.xy - grip.offset) @ axis)) for t in (-1, 1))
            g = tilted_grip(obj, grip, pitch)
            if g is None or not hand_space(obj.xy + g.offset, g.yaw, g.width, g.extra, others):
                continue
            for flip, roll in orientations(g, q, sign):
                cloud, floor = envelope(round(g.width * 1000), round(g.open * 1000), roll, degrees)
                points = None
                for i, height in enumerate(heights(obj.height, floor + margin + 0.001, extent, pitch)):
                    if points is None:
                        points = np.einsum(
                            "ij,jk->ik",
                            cloud,
                            np.array([[axis[0], axis[1], 0], [-axis[1], axis[0], 0], [0, 0, 1]]),
                        )
                        points[:, :2] += obj.xy + g.offset
                    at = points.copy()
                    at[:, 2] += obj.support + height
                    if hit_tree(at, goal):
                        continue
                    low = at[at[:, 2] < 0.18]
                    if len(low):
                        extension = low[:, 2:] * 0.17
                        if np.any(low[:, :2] < bounds[:2] - extension) or np.any(
                            low[:, :2] > bounds[2:] + extension
                        ):
                            continue
                    variants.append(
                        (i + int(flip != 0), replace(g, height=height), sign, flip, degrees, cloud)
                    )
        for _, *item in sorted(variants, key=lambda v: v[0]):
            yield item


def alternate(planner, world, q, w, deadline, route=0, phase=0):
    goal = world.goal
    # Pad clipping assumes a pair of continuous flat faces. The regular
    # contour planner handles curved sides and contacts at tips or recesses.
    objects = sorted(
        (o for o in world.targets if o.kind == "box"), key=lambda o: (world.penalty(o), -o.height)
    )
    # Round robin: an inaccessible grip on the first object should not use
    # the time for all other objects. Cache place corridors within this call.
    streams = [
        contacts_for(
            world, o, q, [v for v in world.objects if v is not o], planner.arm.guard.stand_margin, deadline
        )
        for o in objects
    ]
    cache = {}
    for row in zip_longest(*streams):
        for obj, option in zip(objects, row):
            if time.monotonic() >= deadline:
                return
            if option is None:
                continue
            g, sign, flip, degrees, cloud = option
            pitch = np.deg2rad(degrees)
            others = [o for o in world.objects if o is not obj]
            key = (obj.uid, g.yaw, g.width, tuple(g.offset), g.extra, sign)
            if key not in cache:
                choices = sites(
                    obj, g, goal, others, sign, pitch, bool(route), world.bases, route=route, phase=phase
                )
                cache[key] = sorted(
                    choices,
                    key=lambda c: -c[0]
                    - 0.38 * np.sin(c[1])
                    - 0.8 * ((obj.xy - goal.xy) @ np.array([np.cos(c[1]), np.sin(c[1])])),
                )
            entry = None
            high = 0.18
            if route % 3 == 1:
                high = g.height + np.clip(goal.clearance - obj.height - 0.030, 0.022, 0.075)
            elif route % 3 == 2:
                high = 0.295
            for score, alpha, turn, lead, d in cache[key]:
                if time.monotonic() >= deadline:
                    return
                if world.tried(obj, g, d):
                    continue
                xy = d.xy + rot(turn) @ g.offset
                final = cloud.copy()
                final[:, :2] = np.einsum("ij,kj->ik", cloud[:, :2], rot(alpha)) + xy
                final[:, 2] += (
                    g.height
                    + d.bottom
                    + np.clip(goal.clearance - obj.height - d.bottom - 0.018, 0.0035, 0.006)
                )
                if hit_tree(final, goal):
                    continue
                if entry is None:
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
                            centered=True,
                            route=route,
                        )
                        if entry:
                            break
                        planner.reasons["side:" + why] += 1
                        if "above" not in why:
                            break
                    if entry is None:
                        break
                result, why = carry(
                    entry, obj, d, turn, lead, goal, others, high=high, level=True, route=route
                )
                if result is not None:
                    result.score = score
                    result.side_pitch = degrees
                    result.route = route
                    return result
                planner.reasons["side:" + why] += 1
