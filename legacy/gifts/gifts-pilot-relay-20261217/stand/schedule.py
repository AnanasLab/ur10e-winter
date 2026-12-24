"""Convert the common joint waypoints to the stand's timed servoj stream."""

from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from arm import Way, axis_angle, fast
from sorbonne.model import fk
from collision import swept_tree, neighbours
from sorbonne_control.control import DT


def tcp_pose(q):
    T = fast(q)[0]
    return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()]


def positions(q):
    return fk(q, np.zeros(len(q)))["tcp"][:, :3, 3]


def schedule(a, b, tcps=0.22, acc=0.52, joint=0.675, joint_acc=1.48):
    """Straight in joint space, trapezoidal speed with zero endpoint speeds.
    Bound TCP speed and acceleration on the same joint branch the planner checked.
    """
    delta = b - a
    dist = float(np.max(np.abs(delta)))
    if dist < 1e-8:
        return np.stack([a, b])
    n = max(12, int(np.ceil(dist / 0.032)))
    points = positions(np.linspace(a, b, n + 1))
    slope = max(1e-6, np.linalg.norm(np.diff(points, axis=0), axis=1).max() * n)
    curvature = max(1e-6, np.linalg.norm(np.diff(points, n=2, axis=0), axis=1).max() * n * n)
    v = min(joint / dist, tcps / slope, np.sqrt(0.53 * acc / curvature))
    u = min(joint_acc / dist, 0.78 * acc / slope)
    v = min(v, np.sqrt(u))
    ramp = v / u
    end = ramp + 1 / v
    for _ in range(5):
        count = max(5, int(np.ceil(end / DT)))
        t = np.linspace(0, end, count + 1)
        p = np.where(
            t < ramp,
            0.5 * u * t * t,
            np.where(t > end - ramp, 1 - 0.5 * u * (end - t) ** 2, v * (t - ramp / 2)),
        )
        data = a + delta * p[:, None]
        xyz = positions(data)
        speed = np.diff(xyz, axis=0) / DT
        peak = np.max(np.linalg.norm(speed, axis=1))
        accel = np.max(np.linalg.norm(np.diff(speed, axis=0) / DT, axis=1))
        ratio = max(peak / tcps, np.sqrt(accel / acc))
        if ratio <= 1.001:
            return data
        stretch = ratio * 1.02
        end *= stretch
        ramp *= stretch
        v /= stretch
        u /= stretch**2
    raise ValueError("Не получилось подобрать длительность отрезка")


def speeds(phase, tcps):
    if phase == "slide":
        return min(tcps, 0.055), 0.22
    if phase in ("place", "pick", "insert", "back"):
        return min(tcps, 0.068), 0.32
    if phase in ("approach", "lower"):
        return min(tcps, 0.135), 0.39
    return tcps, 0.56


def edge(q, steps, phase, tcps):
    chunks = [q[None]]
    stops = []
    for step in steps:
        v, a = speeds(step.phase, tcps)
        b = schedule(q, step.q, v, a)
        chunks.append(b[1:])
        stops.append((sum(len(t) for t in chunks) - 1, step))
        q = step.q
    data = np.concatenate(chunks)
    xyz = positions(data)
    return dict(
        q=data,
        dt=DT,
        xyz=xyz,
        start=tcp_pose(data[0]),
        goal=tcp_pose(data[-1]),
        seconds=(len(data) - 1) * DT,
        phase=phase,
        speed=tcps,
        accel=0.56,
        stops=stops,
    )


def check_edge(arm, goal, q, width, steps, others=()):
    # The chess driver moves the fingers between joint programmes. The gap
    # during a block is constant and may differ from the nominal planning gap.
    fixed = [replace(n, nominal=width) for n in steps]
    if not arm.check(q, width, fixed):
        return arm.reason
    return swept_tree(q, width, fixed, goal) or neighbours(q, width, fixed, others)


def open_transit(arm, goal, block, width, others, tcps):
    """Route the open fingers around a high obstacle on the way to or from HOME.

    Each stand programme has a fixed finger gap. A path clear during simultaneous
    rotation and opening can clip a branch at constant width. Only replace the
    outer edge of an unloaded transit, preserving the pickup and release poses.
    """
    if goal.mode != "tree" or block["phase"] not in ("fetch", "withdraw"):
        return
    fetch = block["phase"] == "fetch"
    steps = [s for _, s in block["stops"]]
    start = block["q"][0]
    index = 0 if fetch else len(steps) - 1
    a = start if index == 0 else steps[index - 1].q
    b = steps[index].q
    if not check_edge(arm, goal, a, width, [steps[index]], others):
        return
    phi = axis_angle(a)
    delta = axis_angle(b) - phi
    mid = phi + 0.5 * np.arctan2(np.sin(delta), np.cos(delta))
    tag = "approach-side" if fetch else "leave-side"
    for x in (0.0, goal.xy[0] - 0.16, goal.xy[0] + 0.16):
        for y, z in ((0.188, 0.405), (0.230, 0.490)):
            for angle in (mid, phi, axis_angle(b)):
                q = arm.direct(a, width, np.array([x, y]), z, angle)
                if q is None:
                    continue
                via = Way(tag, q, width, width)
                route = steps[:index] + [via] + steps[index:]
                if not check_edge(arm, goal, start, width, route, others):
                    return edge(start, route, block["phase"], tcps)


def compile_move(p, q, tcps=0.22):
    a = next(i for i, n in enumerate(p.steps) if n.phase == "grip")
    b = next(i for i, n in enumerate(p.steps) if n.phase == "release")
    return [
        edge(q, p.steps[:a], "fetch", tcps),
        edge(p.steps[a].q, p.steps[a + 1 : b], "deliver", tcps),
        edge(p.steps[b].q, p.steps[b + 1 :], "withdraw", tcps),
    ]


def statistics(e):
    v = np.diff(e["xyz"], axis=0) / DT
    dq = np.diff(e["q"], axis=0) / DT
    return dict(
        phase=e["phase"],
        n=len(e["q"]),
        seconds=round(e["seconds"], 4),
        tcp=float(np.linalg.norm(v, axis=1).max()),
        accel=float(np.linalg.norm(np.diff(v, axis=0) / DT, axis=1).max(initial=0)),
        max_joint=float(np.max(abs(dq))),
        max_accel=float(np.max(abs(np.diff(dq, axis=0) / DT), initial=0)),
    )
