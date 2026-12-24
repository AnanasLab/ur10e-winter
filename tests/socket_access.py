"""Kinematic approach screening at the last 45 mm using the actual robot and stand.
No connection to hardware. No grasp/transport feasibility claim."""

from sorbonne.winter import CAP
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from sorbonne_control.tasks import make
from sorbonne_control.layout import TABLE, INV
from sorbonne_control.control import poses, target, Controller, HOME
from sorbonne.model import fk, last, Q0, objects, Config
from sorbonne.mj import Backend
from collections import Counter


def solve(center, alpha, tilt, width, q0, flip):
    d = np.array([np.cos(alpha), np.sin(alpha), 0.0])
    z = -d * np.cos(tilt) - [0, 0, np.sin(tilt)]
    x = np.array([-d[1], d[0], 0]) * flip
    rot = TABLE[:3, :3] @ np.column_stack((x, np.cross(z, x), z))
    p = poses(target(Q0, width))
    T = p["tcp"]
    offset = T[:3, :3].T @ (
        (p["left_inner_finger_pad"][:3, 3] + p["right_inner_finger_pad"][:3, 3]) / 2
        - T[:3, 3]
    )
    xyz = center - rot @ offset

    def error(q):
        h = last(fk(q, 100))["tcp"]
        return np.r_[h[:3, 3] - xyz, R.from_matrix(h[:3, :3] @ rot.T).as_rotvec()]

    r = least_squares(error, q0, method="lm", max_nfev=24)
    if np.linalg.norm(r.fun) > 1e-5:
        return
    return Q0 + (r.x - Q0 + np.pi) % (np.pi * 2) - np.pi


def blocked(backend, x):
    P = poses(x)
    m, d = backend.m, backend.d
    for k in backend.names:
        d.joint("replay_" + k).qpos[:] = np.r_[
            P[k][:3, 3], np.roll(R.from_matrix(P[k][:3, :3]).as_quat(), 1)
        ]
    mj.mj_forward(m, d)
    for c in d.contact:
        a, b = [backend.owner[g] for g in c.geom]
        if c.dist < 0 and "fir" in (a, b) and (a in P or b in P):
            return "branch"
    return ""


def access(spec, i, diam, controller, backend):
    p = np.array(spec["winter"]["sockets"][i])
    goal = np.array(spec["pose"])[:3, 3] + TABLE[:3, :3] @ (
        p - [0, 0, diam / 2 + CAP]
    )
    count = Counter()
    for angle in [0, 20, -20, 40, -40, 65, -65, 90, -90]:
        a = np.arctan2(p[1], p[0]) + np.deg2rad(angle)
        d = TABLE[:3, :3] @ np.array([np.cos(a), np.sin(a), 0])
        for tilt in np.deg2rad([12, 0, 28, -12, 44]):
            for flip in (1, -1):
                q = solve(goal, a, tilt, diam, Q0, flip)
                if q is None:
                    count["ik"] += 1
                    continue
                g = target(q, diam)
                why = controller.guard.path(g, g) or blocked(backend, g)
                if why:
                    count[why] += 1
                    continue
                pre = solve(
                    goal + d * 0.045 - 0.006 * TABLE[:3, 2], a, tilt, diam, q, flip
                )
                if pre is None:
                    continue
                start = target(pre, diam)
                end = target(q, diam + 0.02)
                retreat = target(pre, diam + 0.02)
                steps = [start, g, end, retreat]
                ok = True
                for u, v in zip(steps, steps[1:]):
                    if controller.guard.path(u, v) or any(
                        blocked(backend, x) for x in np.linspace(u, v, 5)
                    ):
                        ok = False
                        break
                if ok:
                    return steps
                count["path"] += 1
    print("rejections", i, count.most_common(4), flush=True)
    return None


def setup(seed=0):
    s = make("ornaments", seed, count=10, extra=3).props()[0]
    c = Controller()
    cfg = Config(engine="mujoco", quality="off", hz=125, physics_hz=500, robot=True)
    b = Backend(cfg)
    b.reset(objects(cfg, dict(objects=[s])), c.frames)
    return s, c, b


if __name__ == "__main__":
    s, c, b = setup()
    for diam in [0.07, 0.05, 0.08]:
        yes = []
        for i in range(13):
            st = access(s, i, diam, c, b)
            if st:
                yes.append(i)
            print(diam, i, bool(st), flush=True)
        print("total", diam, len(yes), yes, flush=True)
    c.close()
