"""Carry a gift out of a tight corner without sliding it along the table."""

import time
import numpy as np
from arm import HOME
from dataclasses import replace
from plan import Plan, tree_route
from insert import approach, clone
from geometry import rot, wrap
from collision import swept_tree, neighbours, payload_reason
from packing import source_grips, hand_space, ring_options


def complete(entry, obj, drop, goal, others, q, w, lift):
    """Preserve the angle to the contact faces from the pickup to the release."""
    g = entry.g
    m = clone(entry.motion)
    a = entry.yaw
    turn = wrap(drop.yaw - obj.yaw)
    dst = drop.xy + rot(turn) @ (entry.src - obj.xy)
    path = [entry.lifted, *tree_route(entry.lifted, dst, goal, goal.canopy + 0.078), dst]
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = max(0.00001, lengths.sum())
    previous = 0.0
    for i, length in enumerate(lengths):
        count = max(1, int(np.ceil(length / 0.133)), int(np.ceil(abs(turn) * length / total / 0.59)))
        for u in np.arange(1, count + 1) / count:
            yaw = turn * (previous + length * u) / total
            tip = path[i] * (1 - u) + path[i + 1] * u
            m.cart("carry", tip, lift, a + yaw, g.width, 0.0, tilt=-entry.tilt, side=entry.side + yaw)
            if m.reason:
                return None, m.reason
        previous += length
    z = drop.bottom + g.height + 0.006
    kw = dict(tilt=-entry.tilt, side=entry.side + turn)
    m.cart("lower", dst, z + 0.052, a + turn, g.width, 0.0, **kw)
    m.cart("place", dst, z, a + turn, g.width, 0.0, hold=0.05, **kw)
    m.joint("release", m.q, g.open, hold=0.09)
    m.cart("withdraw", dst, lift, a + turn, g.width, g.open, nominal=g.open, **kw)
    if m.reason:
        return None, m.reason
    m.joint("observe", HOME, 0.026, hold=0.11)
    if m.reason:
        return None, m.reason
    why = payload_reason(obj, m.seq, goal, others)
    if why:
        return None, why
    why = swept_tree(q, w, m.seq, goal) or neighbours(q, w, m.seq, others)
    if why:
        return None, why
    return Plan(obj, g, drop, m.seq, drop.xy), ""


def angled(planner, q, w, obj, goal, others, options, until):
    """Try a small inward pitch while keeping both contacts vertically opposed."""
    tried = {}
    for grip, drop in options:
        for pitch in (0.16, 0.29, 0.41):
            for sign in (1, -1):
                if time.monotonic() >= until:
                    return
                lift = max(
                    0.222 if goal.mode == "ring" else 0.274,
                    drop.bottom + 0.125,
                    max((o.height + o.support + 0.068 for o in others), default=0.0),
                )
                key = (tuple(grip.offset), grip.yaw, grip.extra, sign, pitch, lift)
                if key not in tried:
                    e, why = approach(
                        planner.arm, q, w, obj, grip, goal, others, pitch, sign, 0, False, high=lift
                    )
                    if e is None and goal.mode == "tree" and "above:" in why:
                        e, why = approach(
                            planner.arm, q, w, obj, grip, goal, others, pitch, sign, 0, True, high=lift
                        )
                    if not e:
                        planner.reasons["incline:" + why] += 1
                    tried[key] = e
                e = tried[key]
                if not e:
                    continue
                turn = wrap(drop.yaw - obj.yaw)
                at = drop.xy + rot(turn) @ e.g.offset
                if not hand_space(at, e.g.yaw + turn, e.g.width, e.g.extra, others, drop.bottom):
                    continue
                plan, why = complete(e, obj, drop, goal, others, q, w, lift)
                if plan:
                    return plan
                planner.reasons["incline:" + why] += 1


def corner_pick(planner, world, q, w, until):
    for obj in world.targets:
        others = [o for o in world.objects if o is not obj]
        sites = ring_options(obj, world.goal, world.bases, others)
        if not sites:
            continue
        grips = list(source_grips(obj, others, True))
        choices = grips + [replace(g, extra=0.008) for g in grips if g.extra > 0.01]
        opts = ((g, d) for d in sites for g in choices if not world.tried(obj, g, d))
        p = angled(planner, q, w, obj, world.goal, others, opts, until)
        if p:
            return p
