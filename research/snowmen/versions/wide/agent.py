"""Snowmen. SDK measurements only. Work in mm in the calibrated table frame."""

import numpy as np
from arm import Q0, times
from plan import Planner, closed
from vision import HEIGHT, KEYS, check, find, fit, views


class Stop(Exception):
    pass


class Robot:
    def __init__(self, env):
        self.env = env
        self.slow = False
        self.o = env.observe()

    async def fresh(self, delay=0.06):
        """All four exposures must be newer than the last settled motion."""
        t = self.o["time"] + delay
        while True:
            self.o = o = await self.env.next_observation(self.o["tick"])
            if o["time"] > t + 2.0:
                raise Stop("camera timeout")
            if (
                len(o["frames"]) == 4
                and len(o["images"]) == 4
                and min(v["capture"] for v in o["frames"].values()) >= t
                and np.max(abs(o["dq"])) < 0.005
            ):
                return views(o)

    async def jaw(self, width):
        result = await self.env.gripper.target(width * 0.001)
        self.o = self.env.observe()
        if (
            result["status"] != "succeeded"
            or self.o["gripper_width"] is None
            or not np.isfinite(self.o["gripper_width"])
        ):
            raise Stop(result)
        return self.o["gripper_width"] * 1000

    async def arm(self, q):
        pts = np.vstack([self.o["q"], q])
        dt = times(pts, self.slow)
        for slow in (1, 1.3):
            result = await self.env.follow_trajectory(dt * slow, q, expected_start=pts[0])
            self.o = self.env.observe()
            if result["status"] == "succeeded" and np.max(abs(self.o["q"] - q[-1])) < 0.003:
                return True
            if result["status"] != "rejected":
                raise Stop(result)
            reason = result["reason"]
            if not self.slow and (reason.startswith("Speed") or reason == "Outside stand dynamics"):
                # Nothing executed. Reobserve and replan the whole transfer with
                # stricter dynamics and clearance instead of repeating a rejected move.
                self.slow = True
                break
            if not reason.startswith(("Speed", "Stop at")):
                break
        print("rejected", result)
        return False

    async def execute(self, m):
        q, w = m.q, m.w
        opened, limit = w + 19, closed(m.p, w)
        if abs(await self.jaw(opened) - opened) > 2:
            raise Stop("jaw not open")
        if not await self.arm(q[1:4]):
            return False
        gap = await self.jaw(limit)
        print("grasp", round(gap, 2), round(w, 2))
        held = limit + 0.6 < gap < w + (4 if m.insert else 7)
        if held:
            held = await self.arm(q[4:9])
        if abs(await self.jaw(opened) - opened) > 2:
            raise Stop("release failed")
        if not await self.arm(q[9:] if held else q[2::-1]):
            raise Stop("retreat")
        return held


def seated(d):
    return d is not None and np.linalg.norm(d[0]) < 4.2 and d[1] > 0.58


class Builder:
    def __init__(self, robot):
        self.robot = robot
        self.planner = Planner()
        self.towers, self.confirmed, self.failed = [], [], []
        self.base = self.body = self.staged = None
        self.moves = 0

    @property
    def plan(self):
        return self.planner.plan

    def attempts(self, p):
        return sum(f == p.f and np.linalg.norm(x - p.xy) < 35 for f, x in self.failed)

    def scan(self, cams):
        blocked = self.towers + ([self.base.xy] if self.base else [])
        parts = []
        centers, extra = find(cams)
        for i, c in enumerate(centers + extra):
            if any(np.linalg.norm(c[:2] - a) < 78 for a in blocked):
                continue
            p = fit(cams, np.r_[c[:2], 26.0])
            if i >= len(centers) and (not p or p.n < 3 or p.err > 2.1 or np.linalg.norm(p.xy - c) > 13):
                continue
            # Keep the identity of a just-staged part only when the local fit
            # supports it. A hat, pompom and earmuffs can look alike from above.
            a = self.staged
            if a and np.linalg.norm(c[:2] - a.xy) < 25:
                if not p or (not p.up and a.err < p.err + 0.22) or a.err < p.err - 0.35:
                    p = a
            if (
                p
                and p.n >= 2
                and p.err < (2.05 if p.n == 2 else 2.6)
                and np.linalg.norm(p.xy - c[:2]) < 34
            ):
                if p.up:
                    d = check(cams, p.f, p.c, p.r)
                    if d and d[1] > 0.73 and np.linalg.norm(d[0]) < 3.8:
                        # Upper arcs are still visible next to a shadow or specular patch.
                        p.c[:2] += d[0][:2] * (0.85 if p.f in KEYS[2:] else 0.5)
                p.retry = bool(self.attempts(p))
                parts.append(p)
        self.staged = None
        return parts

    def choose(self, parts):
        def rank(p):
            return (
                6 * p.retry
                + p.err
                + abs(p.c[0]) / 500
                + max(0, abs(p.c[1]) - 148) / 60
                + (0 if p.up else 8 + max(0, p.theta - 90) * 0.07 - min(0.45, p.margin))
            )

        ordered = sorted([p for p in parts if self.attempts(p) < 2], key=rank)
        bases = [self.base] if self.base else [p for p in ordered if p.f == "base" and p.up]
        want = KEYS[2:] if self.body else ["scarf"]
        targets = [p for p in ordered if p.f in want]
        if not targets or (not self.body and not any(p.f in KEYS[2:] for p in ordered)):
            return
        carry = self.towers + ([self.base.xy] if self.base else [])
        for b in bases:
            # Keep access to neighbours: after the body is placed the full
            # column becomes a protected obstacle, even for an adjacent head.
            if not self.base and any(a is not b and np.linalg.norm(a.xy - b.xy) < 92 for a in parts):
                m = self.plan(b, parts, carry)
                if m:
                    return m, None
            for p in targets:
                if not p.up:
                    continue
                m = self.plan(p, parts, self.towers, b)
                if m:
                    return m, b
        pool = targets if bases else [p for p in ordered if p.f == "base"]
        # If only a remote base remains and upright torsos cannot reach it,
        # move the base inwards rather than regrasping every torso.
        if not self.base and any(p.up for p in targets):
            for b in bases:
                if abs(b.c[0]) > 400 or abs(b.c[1]) > 145:
                    m = self.plan(b, parts, carry)
                    if m:
                        return m, None
        for p in pool:
            if p.up:
                continue
            m = self.plan(p, parts, carry)
            if m:
                return m, None
        for p in pool:
            if p.up and abs(p.c[0]) < 400 and abs(p.c[1]) < 155:
                continue
            m = self.plan(p, parts, carry, relocate=True)
            if m:
                return m, None

    async def verify(self, cams, m, base):
        f = m.p.f
        pred = np.r_[base.xy, HEIGHT[f] + (44 if f == "scarf" else 86)]
        seat = (f, pred, m.r)
        measurements = []
        for i in range(3):
            if i:
                cams = await self.robot.fresh(0.22)
            d = check(cams, *seat)
            print("seat", d)
            if seated(d):
                measurements.append(d[0])
                if len(measurements) >= 2 and np.linalg.norm(measurements[-1] - measurements[-2]) < 2.8:
                    self.moves = 0
                    if f == "scarf":
                        # The buttons are the new reference for the head.
                        base.r = m.r
                        self.base, self.body = base, seat
                    else:
                        self.confirmed.append(seat)
                        self.towers.append(base.xy)
                        self.base = self.body = None
                        print("confirmed", len(self.confirmed))
                    return cams
            if i == 1 and not measurements:
                break
        print("not seated")
        self.failed.append((f, m.p.xy))
        # If a head may still be there or the support has moved, protect this
        # zone. Never press a second part onto an uncertain stack.
        if (
            measurements
            or (d and d[1] > 0.51 and np.linalg.norm(d[0]) < 12)
            or (self.body and not seated(check(cams, *self.body)))
        ):
            self.towers.append(base.xy)
            self.base = self.body = None
        return cams

    async def build(self):
        bot = self.robot
        cams = await bot.fresh(1.6)
        while bot.o["time"] < 393 and self.moves < 8:
            if self.body and not seated(check(cams, *self.body)):
                cams = await bot.fresh(0.25)
                if not seated(check(cams, *self.body)):
                    print("support moved")
                    self.towers.append(self.base.xy)
                    self.base = self.body = None
            parts = self.scan(cams)
            print("scan", round(bot.o["time"], 2), len(self.towers), parts)
            decision = self.choose(parts)
            if not decision:
                break
            m, base = decision
            print("move", m)
            bot.o = bot.env.observe()
            if bot.o["time"] > 394 or np.max(abs(bot.o["q"] - Q0)) > 0.003:
                break
            slow = bot.slow
            if slow and bot.o["time"] + times(m.q, True)[-1] + 18 > 420:
                break
            self.moves += 1
            held = await bot.execute(m)
            cams = await bot.fresh()
            if slow != bot.slow:
                self.planner.guard.close()
                self.planner = Planner(bot.slow)
                continue
            if not held:
                self.failed.append((m.p.f, m.p.xy))
                print("no grip")
            elif m.insert:
                cams = await self.verify(cams, m, base)
            else:
                p = fit(cams, np.r_[m.goal[:2], HEIGHT[m.p.f]], [m.p.f])
                if p and not p.up and m.p.f in KEYS[2:]:
                    # Side and top are easily confused on the round heads. Require
                    # a second, 3-D contour test before accepting the vertical fit.
                    a = fit(cams, np.r_[m.goal[:2], HEIGHT[m.p.f]], [m.p.f], upright=True)
                    if a and a.err < p.err + 0.35 and np.linalg.norm(a.xy - m.goal[:2]) < 16:
                        d = check(cams, a.f, a.c, a.r)
                        if d and d[1] > 0.82 and np.linalg.norm(d[0]) < 2.4:
                            p = a
                print("stage", p)
                if p and p.n >= 2 and p.err < 2.45 and p.up and np.linalg.norm(p.xy - m.goal[:2]) < 26:
                    self.staged = p
                else:
                    self.failed.append((m.p.f, m.p.xy))
                    # A part can roll at the new site after release. Avoid
                    # repeating a failed approach there with the same angle.
                    if not m.p.up and m.r[2, 2] > 0.72 and p and p.theta >= m.p.theta - 8:
                        self.failed.append((m.p.f, m.goal[:2]))
        if self.confirmed:
            cams = await bot.fresh(0.5)
            print("final", [seated(check(cams, *s)) for s in self.confirmed])


async def run(env):
    try:
        await Builder(Robot(env)).build()
    except Stop as ex:
        print("stop", ex)
