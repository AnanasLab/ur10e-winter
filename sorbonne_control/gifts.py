"""Task adapter. Only the evaluator has access to physical states and contact reports."""

import numpy as np
from itertools import combinations
from .scoring import assess_stop, outcome, active_pairs
from sorbonne.festive import outline, extrude, RADIUS, CLEARANCE, COM
from .layout import generate, INV, DENSITY, mode_for_seed, selection, CATALOG, PROFILE

# The scoring zone is independent of ring geometry and spawn exclusion.
TREE_SCORE_RADIUS = 0.150  # m from the current trunk axis

# Beyond this angle the vertical through the COM is outside the support disk.
TIP_COS = COM / np.hypot(COM, 0.04)
SETTLE_TICKS = 250
WINDOW = 250  # 0.5 s at 500 Hz
SLOW = 0.01
SPIN = 0.25


class Gifts:
    DEFAULT_LIMIT_S = 7 * 60

    def __init__(self, mode=None, seed=0, density=DENSITY, demo=False, count=None):
        self.mode = mode_for_seed(seed) if mode in (None, "gifts") else mode
        self.seed = seed
        self.specs = generate(self.mode, seed, density, demo, count)
        self.profile = (
            "demo-6" if demo else PROFILE if len(self.specs) == 8 else "custom"
        )
        self.catalog = (
            None if demo else [CATALOG[j] for j in selection(seed, len(self.specs) - 1)]
        )
        self.names = [s["name"] for s in self.specs[:-1]]
        self.corners = {
            s["name"]: extrude(
                outline(s["form"], tuple(s["size"])),
                -s["size"][2] / 2,
                s["size"][2] / 2,
            )
            for s in self.specs[:-1]
        }
        self.allowed = set()
        self.reset()

    def reset(self):
        self.success_at = self.fall_at = None
        self.error = None
        self.lift = 0.0
        self.elapsed = 0
        self.remaining = None
        self.reasons = {k: set() for k in self.names}
        self.initial = {}
        self.max_tilt = 0.0
        self.halt_tick = None

    def props(self):
        return self.specs

    def attach(self, env):
        self.reset()
        self.allowed = {
            tuple(sorted(pair))
            for pair in combinations(
                [*self.names, self.mode, "working_surface", *env.controller.frames], 2
            )
            if any(k in self.names or k == self.mode for k in pair)
        }
        env.scene.monitor = self.substep

    def update(self, env):
        pass  # All contact and stability tests use the faster solver clock.

    @property
    def terminal(self):
        return self.fall_at is not None

    def substep(self, truth):
        self.elapsed += 1
        objs = truth["objects"]
        if self.mode == "tree":
            up = objs["tree"]["pose"][:3, 2]
            self.max_tilt = max(
                self.max_tilt, float(np.arccos(np.clip(up[2], -1.0, 1.0)))
            )
            if up[2] < TIP_COS and not self.terminal:
                self.fall_at = self.elapsed
        if self.remaining is None or self.remaining <= 0 or self.terminal:
            return
        self.remaining -= 1
        if self.remaining >= WINDOW:
            return
        active = active_pairs(truth)
        # Any connected group borne only by the hand must also be rejected.
        support = {"working_surface", self.mode}
        for _ in self.names:
            for a, b in active:
                if a in support and b in self.names:
                    support.add(b)
                if b in support and a in self.names:
                    support.add(a)
        origin = INV @ objs[self.mode]["pose"]
        for k in self.names:
            obj = objs[k]
            p = INV @ obj["pose"]
            fail = self.reasons[k]
            if not np.isfinite(p).all() or not np.isfinite(obj["velocity"]).all():
                fail.add("invalid_state")
                continue
            if self.mode == "ring":
                xy = self.corners[k] @ p[:2, :3].T + p[:2, 3] - origin[:2, 3]
                if np.max(np.sum(xy**2, axis=1)) > (RADIUS + 1e-8) ** 2:
                    fail.add("outside")
            else:
                point = origin[:3, :3].T @ (p[:3, 3] - origin[:3, 3])
                if not (
                    0 <= COM + point[2] <= CLEARANCE
                    and point[:2] @ point[:2] <= TREE_SCORE_RADIUS**2
                ):
                    fail.add("outside")
            if k not in support:
                fail.add("unsupported")
            if any(
                (a == k and b in self.links) or (b == k and a in self.links)
                for a, b in active
            ):
                fail.add("robot_contact")
            ref = self.initial.setdefault(k, p)
            vel = obj["velocity"]
            if (
                np.linalg.norm(vel[:3]) > SLOW
                or np.linalg.norm(vel[3:]) > SPIN
                or np.linalg.norm(p[:3, 3] - ref[:3, 3]) > 0.002
                or (p[:3, :3] * ref[:3, :3]).sum() < 1 + 2 * np.cos(np.deg2rad(2))
            ):
                fail.add("moving")

    def finish(self, env, status="finished"):
        if env.scene.monitor != self.substep:
            raise RuntimeError("Attach Gifts after reset and finish only once")
        self.halt_tick = env.tick
        env.stop()
        self.links = set(env.controller.frames)
        self.remaining = 4 * SETTLE_TICKS
        while self.remaining > 0 and not self.terminal:
            env.advance()
        if self.terminal:
            status = "tree_fell"
        valid = assess_stop(status)
        scored = [k for k in self.names if valid and not self.reasons[k]]
        result = dict(
            status=status,
            score=len(scored),
            maximum=len(self.names),
            counted=scored,
            outcome=outcome(len(scored), len(self.names)),
            success=len(scored) == len(self.names),
            stop_tick=self.halt_tick,
            mode=self.mode,
            seed=self.seed,
            reasons={
                k: sorted(v) if valid else [status] for k, v in self.reasons.items()
            },
            tree_fell_s=None if not self.terminal else self.fall_at / 500,
            max_tree_tilt_deg=float(np.rad2deg(self.max_tilt))
            if self.mode == "tree"
            else None,
        )
        env.scene.monitor = None
        return result
