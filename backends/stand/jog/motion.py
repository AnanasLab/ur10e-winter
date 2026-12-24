"""Measured-state jogging. The jaw stays at its measured opening."""

from copy import copy
import time
import numpy as np
from sorbonne.model import angle, gap
from sorbonne.mj import mj
from sorbonne_control.control import Controller, DT, poses, vector, PROFILE
from scipy.spatial.transform import Rotation

LIMIT = PROFILE.tcp_speed
OFFSET = np.array([0.0, 0.0, 0.2405, 0.0, 0.0, 0.0])
VALID = set("adwvsrfeq123456") | {"up", "down", "left", "right", "shift"}


def feedback(q, pos):
    if type(pos) is not int or not 0 <= pos <= 255:
        raise ValueError("Нет данных захвата")
    return vector(np.r_[q, angle(pos)])


class Planner:
    """One reference generator for Isaac and UR, plus measured-state checks."""

    def __init__(self):
        self.controller = Controller()
        self.g = self.controller.guard

    @property
    def why(self):
        return self.controller.why

    def close(self):
        self.controller.close()

    def reset(self, x):
        reason = self.g.path(x, x)
        if reason:
            raise RuntimeError("Граница · " + reason)
        self.controller.reset(x)

    def _checked_goal(self, x, plan):
        issue = self.g.path(x, plan.x)
        if issue:
            raise RuntimeError("Отклонение от пути · " + issue)
        return plan.x[:6].copy()

    def drive(self, x, dq, keys, *, deadline=None, publish=None):
        # Stage one tick. Controller.commit replaces its arrays and frames, so
        # the shared guard can check a proposal without advancing the live state.
        c = self.controller
        proposal = copy(c)
        reason = c.braking_path(x, vector(np.r_[dq, 0.0]))
        if reason:
            proposal.brake(reason)
        else:
            proposal.keys(set(keys) & VALID, deadline=deadline)
        goal = self._checked_goal(x, proposal)
        late = deadline is not None and time.monotonic() >= deadline
        if not late and (publish is None or publish(goal, deadline=deadline)):
            c.commit(proposal.v, proposal.why)
            return goal

        # The final geometry check or packet preparation used up the budget.
        # Brake from the last accepted state, never from the discarded tick.
        c.brake("deadline")
        goal = self._checked_goal(x, c)
        if publish is not None:
            publish(goal)
        return goal

    def measure(self, x):
        # Reuse the collision library's transformed geometries. AABB separation
        # gives a lower bound. Stop only when no remaining pair can be closer.
        g = self.g
        g.inspect(x, 0.001)
        m, d = g.s.model, g.s.data
        R = d.geom_xmat.reshape(-1, 3, 3)
        c = d.geom_xpos + np.einsum("ijk,ik->ij", R, m.geom_aabb[:, :3])
        h = np.einsum("ijk,ik->ij", np.abs(R), m.geom_aabb[:, 3:])

        def nearest(i, j):
            lb = np.max(abs(c[i] - c[j]) - h[i] - h[j], axis=-1)
            ii, jj = np.broadcast_arrays(i, j)
            best = 3.0
            pt = np.empty(6)
            result = None
            for k in np.argsort(lb.ravel()):
                if lb.flat[k] > best:
                    break
                a = int(ii.flat[k])
                b = int(jj.flat[k])
                v = mj.mj_geomDistance(m, d, a, b, best + 0.000001, pt)
                if not np.isfinite(v):
                    raise RuntimeError("Ошибка геометрии")
                if v < best:
                    best = v
                    result = dict(
                        mm=1000 * v,
                        link=g.names[a].removeprefix("arm_"),
                        part=g.names[b].split("__")[0].removeprefix("arm_"),
                        points=(pt * 1000).tolist(),
                    )
            if result is None:
                raise RuntimeError("Не найдена ближайшая пара")
            return result

        arm = g.s.arm[:, None]
        stand = g.s.parts[None, :]
        tool = arm[
            [
                g.s.names[i] == "tool0"
                or "finger" in g.names[i]
                or "knuckle" in g.names[i]
                or "robotiq" in g.names[i]
                for i in g.s.arm
            ]
        ]
        frames = poses(x)
        return dict(
            stand=nearest(arm, stand),
            tool=nearest(tool, stand),
            own=nearest(*g.pairs.T),
            width=1000 * gap(frames),
            q=np.degrees(x[:6]).tolist(),
            tcp=(1000 * frames["tcp"][:3, 3]).tolist(),
            rot=np.degrees(
                Rotation.from_matrix(frames["tcp"][:3, :3]).as_rotvec()
            ).tolist(),
            joint=float(np.degrees(np.min(2 * np.pi - abs(x[:6])))),
        )
