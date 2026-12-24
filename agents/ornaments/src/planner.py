"""Choose grasps and joint-space routes before touching the decoration."""
import time
import numpy as np
from sorbonne.model import fk as transforms
from motion import INV, Z, blocked, grasp, ik, offset, rest, safe, valid
from vision import direction


def cable_distance(q, cups):
    # Even a slack cable must reach from one anchor to the other via the
    # obstacle. Favour the hand orientation taking the cups out of reach.
    links = transforms(q, 0)
    distance = 0
    for link, x, y, z in [('forearm_link', 0.043, -0.05, 0.45), ('tool0', 0.045, -0.078, -0.003)]:
        anchor = (INV @ links[link] @ [x, y, z, 1])[:, :3]
        distance += np.linalg.norm(anchor[:, None] - cups, axis=2)
    return distance.min(1)


def star_plan(q0, p, a, top, cups):
    # Near the rim, a high vertical transfer can force the forearm outside
    # the stand. A lower pregrasp/exit and shallower pitch can be feasible.
    for high, lift, release, tilts in [(0.18, 0.22, 0.255, [24, 33, 18, 42]),
                                       (0.14, 0.14, 0.235, [22, 18, 16, 24, 33])]:
        yield q0, 0.064
        plan = yield from star_path(q0, p, a, top, cups, high, lift, release, tilts)
        if plan:
            return plan


def star_path(q0, p, a, top, cups, high, lift, release, tilts):
    # The face normal fixes the closing axis, but yaw at the seat is free.
    args = np.array([(a + k * np.pi, b, f, h) for b in tilts for k in [0, 1]
                     for f in [1, -1] for h in [1.32, 1.88, 0.94]])
    before, beta, flip, after = args.T
    delta = (after - before + np.pi) % (2 * np.pi) - np.pi
    tilt = np.deg2rad(beta)[:, None, None]
    path = np.array([p + Z * h for h in (high, 0.070, 0, 0.082, lift)] + [
        [p[0] * 0.78, 0.5 * p[1] + 0.06, 0.53], [0.105, 0.075, 0.704], [-0.045, 0.04, 0.80],
        top + [0.042, 0.016, 0.205], top + 0.19 * Z, top + 0.158 * Z, top + 0.115 * Z, top + release * Z])
    a = before[:, None] + delta[:, None] * np.array([0] * 5 + [0.23, 0.56, 0.82] + [1] * 5)
    d = direction(a)
    r = grasp(np.cross(Z, d) * flip[:, None, None], -np.cos(tilt) * Z - np.sin(tilt) * d)
    g = path - r @ offset(0.030)
    q = ik(g.reshape(-1, 3), r.reshape(-1, 3, 3)).reshape(len(args), -1, 6)
    dist = np.abs(np.diff(q, axis=1)).max(-1)
    score = dist.sum(1) + np.abs(q[:, 0] - q0).max(1) + abs(beta - 27) * 0.017 + 0.3 * abs(delta)
    if cups:
        distance = cable_distance(q[:, 2], [p for p, _ in cups])
        score += 24 * np.maximum(0.478 - distance, 0)  # 450 mm + clearance
    started = time.monotonic()
    for i in np.argsort(score):
        if time.monotonic() - started > 0.045:
            yield q0, 0.064
            started = time.monotonic()
        u = q[i]
        if not valid(u).all() or dist[i].max() > 2.2:
            continue
        plan = np.vstack((q0, u[:3], u[2], u[3:12], u[11], u[12]))
        widths = [0.064] * 4 + [0.029] * 10 + [0.067] * 2
        if (safe(plan, widths) and not blocked(plan[-1], 0.067, rest, 0.067)
                and not blocked(u[2], 0.064, u[2], 0.0)):
            return list(zip(plan[1:], widths[1:]))
