"""Snowmen. SDK measurements only. Work in mm in the calibrated table frame."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from arcs import recover
import pin
from arm import Q0
from sweep import MAX_ADVANCE, Sweep, transfer_time
from look import poses
from sorbonne_control.control import target
from plan import clear
from plan import Planner, closed
from vision import HEIGHT, KEYS, check, find, fit, views, hypotheses


class Stop(Exception):
    pass


class Robot:
    def __init__(self, env):
        self.env = env
        self.o, _ = env.reset()
        self.goal = self.o["q"].copy()
        self.width = min(0.14, self.gap() / 1000.0)
        self.blocks = 0
        if not np.all(np.isfinite(self.goal)) or max(abs(self.goal - Q0)) > 0.003:
            raise Stop("not home")

    def gap(self):
        g = self.o["gripper_width"]
        if g is None or not np.isfinite(g) or not 0 <= g <= 0.142:
            raise Stop("no jaw feedback")
        return g * 1000

    def tick(self):
        for _ in range(5):
            self.o, _, end, timeout, i = self.env.step(
                dict(q_target=self.goal, gripper_width=self.width)
            )
            if end or timeout:
                raise Stop("end")
            if self.o["motion_blocked"] or i.get("motion_blocked"):
                self.blocks += 1
                if self.blocks > 3:
                    raise Stop(("blocked", i.get("reason")))
            else:
                self.blocks = 0
            if i.get("accepted", True):
                return self.o
            if i.get("reason") != "late":
                raise Stop(i.get("reason"))
        raise Stop("repeated latency")

    def compute(self, fn, *args):
        # Never submit a motion straight from a potentially late inference.
        # Only the main thread touches Gym. All vision is on immutable snapshots.
        with ThreadPoolExecutor(1) as pool:
            work = pool.submit(fn, *args)
            while not work.done():
                self.tick()
            return work.result()

    def fresh(self, delay=0.10):
        t = self.o["time"] + delay
        while True:
            o = self.tick()
            if o["time"] > t + 4:
                raise Stop("camera timeout")
            if (
                len(o["images"]) == len(o["frames"]) == 4
                and max(abs(o["dq"])) < 0.005
                and all(
                    t <= v["capture"]
                    and o["time"] - v["capture"] < 0.55
                    and max(abs(v["q_image"] - self.goal)) < 0.003
                    for v in o["frames"].values()
                )
            ):
                return views(o)

    def jaw(self, width, contact_max=None):
        # Gym exposes aperture, not transaction completion. A stationary sample
        # between two actuator segments is not evidence that the goal was met.
        self.width = width * 0.001
        t0 = self.o["time"]
        initial = anchor = self.gap()
        since = None
        timeout = 3.0 + abs(initial - width) / 20.0
        while self.o["time"] < t0 + timeout:
            self.tick()  # keep the arm stationary and the same jaw target active
            g, now = self.gap(), self.o["time"]
            if since is None or abs(g - anchor) >= 0.15:
                anchor, since = g, now
            if contact_max is None:
                # Free opening/pre-shaping: never advance the arm off target.
                if abs(g - width) <= 2 and now - since >= 0.28:
                    return g
            elif now - since >= 0.65 and initial - g > 5 and g <= contact_max:
                # Closure can stop on the part. Allow multiple feedback periods
                # through a POS pause. execute() checks for empty and lost grips.
                return g
        raise Stop("jaw target not confirmed")

    def arm(self, path, near=False):
        # Stream monotonically along the collision-checked chords. Do not
        # round corners towards a part or jump ahead after a slow observation.
        sweep = Sweep(np.vstack([self.goal, path]), near)
        now = start = self.o["time"]
        elapsed = 0.0
        settled = None
        while now - start < sweep.seconds() + 4.0:
            self.goal = sweep.at(elapsed)
            obs = self.tick()
            if self.blocks:
                raise Stop("controller blocked sweep")
            dt = obs["time"] - now
            now = obs["time"]
            if elapsed >= sweep.total:
                if (
                    max(abs(obs["q"] - self.goal)) < 0.00012
                    and max(abs(obs["dq"])) < 0.002
                ):
                    if settled is None:
                        settled = now
                    if now - settled >= 0.14:
                        return
                else:
                    settled = None
            elapsed += min(max(dt, 0.0), MAX_ADVANCE)
        raise Stop(("pose timeout", "settle" if elapsed >= sweep.total else "stream",
                    round(elapsed, 3), round(sweep.total, 3),
                    float(max(abs(obs["q"] - self.goal))), float(max(abs(obs["dq"])))))

    def execute(self, m):
        q, w = m.q, m.w
        opened, limit = w + 19, closed(m.p, w)
        if abs(self.jaw(opened) - opened) > 2:
            raise Stop("jaw not open")
        print("approach", round(self.o["time"], 2))
        self.arm(q[1:2])
        print("descend", round(self.o["time"], 2))
        self.arm(q[2:4], near=True)
        print("close", round(self.o["time"], 2))
        gap = self.jaw(limit, w + (4 if m.insert else 7))
        print("grasp", round(gap, 2), round(w, 2))
        held = limit + 0.6 < gap < w + (4 if m.insert else 7)
        if held:
            self.arm(q[4:5], near=True)
            held = limit + 0.6 < self.gap() < w + 7
            if held:
                self.arm(q[5:6], near=True)
                self.arm(q[6:7])
                self.arm(q[7:9], near=True)
        if abs(self.jaw(opened) - opened) > 2:
            raise Stop("release failed")
        self.arm(q[9:11] if held else q[2:0:-1], near=True)
        self.arm(q[-1:])
        return held


def seated(d):
    return d is not None and np.linalg.norm(d[0]) < 4.2 and d[1] > 0.58


class Builder:
    def __init__(self, robot):
        self.robot = robot
        self.planner = Planner()
        self.towers, self.confirmed, self.failed = [], [], []
        self.base = self.body = self.staged = None
        self.uncertain = []
        self.moves = 0
        self.roll = []
        self.memory = []
        self.round = 0

    @property
    def plan(self):
        return self.planner.plan

    def attempts(self, p):
        return sum(f == p.f and np.linalg.norm(x - p.xy) < 35 for f, x in self.failed)

    def scan(self, cams):
        blocked = self.towers + ([self.base.xy] if self.base else [])
        parts = []
        centers = find(cams, 0.49 if self.round else 0.58)
        # Only use past centres to seed a *new* contour fit, never to grasp.
        for c in self.memory:
            if all(np.linalg.norm(a - c) > 18 for a in centers):
                centers.append(c)
        self.planner.views = cams
        self.uncertain = []
        self.alternates = {}
        for c in centers:
            if any(np.linalg.norm(c - a.xy) < 33 for a in parts):
                continue
            if any(np.linalg.norm(c[:2] - a) < 78 for a in blocked):
                continue
            choices = hypotheses(cams, np.r_[c[:2], 26.0])
            if self.round and (not choices or choices[0].err > 1.31):
                alt = recover(cams, np.r_[c[:2], 26.0])
                if alt:
                    choices = [alt]
            if not choices:
                continue
            p = choices[0]
            if any(np.linalg.norm(p.xy - a) < 78 for a in blocked) or any(
                np.linalg.norm(p.xy - a.xy) < 43 for a in parts
            ):
                continue
            # Keep the identity of a just-staged part only when the local fit
            # supports it. A hat, pompom and earmuffs can look alike from above.
            a = self.staged
            if a and np.linalg.norm(c[:2] - a.xy) < 25:
                if (not p.up and a.err < p.err + 0.22) or a.err < p.err - 0.35:
                    p = a
            if (
                p
                and p.n >= 2
                and p.err < (1.62 if p.n == 2 else 1.85)
                and np.linalg.norm(p.xy - c[:2]) < 34
            ):
                if p.f == "scarf" and (p.err > 0.8 or p.margin < 0.08):
                    # A near-spherical contour can fit upside down even with
                    # the exposed pin pointing up. Require fresh confirmation.
                    p = pin.upright(cams, p) or p
                if p.up and not getattr(p, "pin", False):
                    d = check(cams, p.f, p.c, p.r)
                    if d and d[1] > 0.73 and np.linalg.norm(d[0]) < 3.8:
                        # Upper arcs are still visible next to a shadow or specular patch.
                        p.c[:2] += d[0][:2] * (0.85 if p.f in KEYS[2:] else 0.5)
                # Follow a recently dropped part within one diameter. Avoid
                # confusing the new pose with a failed grip at the old location.
                rolls = max(
                    [
                        n
                        for name, xy, n, angle in self.roll
                        if name == p.f
                        and np.linalg.norm(p.xy - xy) < 50
                        and p.theta > angle - 15
                    ]
                    + [0]
                )
                p.retry = max(self.attempts(p), min(4, rolls))
                parts.append(p)
                self.alternates[p] = [
                    x
                    for x in choices
                    if x.f != p.f
                    and x.err < p.err + 0.16
                    and x.err < 1.6
                    and np.linalg.norm(x.xy - p.xy) < 9
                ]
                # A nearly tied alternate class or axis calls for an independent
                # local fit before committing a grasp. Never fill a class by quota.
                if (
                    getattr(p, "pin", False)
                    or p.err > 1.3
                    or (p.n == 2 and p.margin < 0.07)
                    or any(a.f != p.f and a.err < p.err + 0.09 for a in choices)
                ):
                    self.uncertain.append(p)
        self.staged = None
        self.memory = [p.xy for p in parts] + [
            c for c in self.memory if all(np.linalg.norm(a.xy - c) > 36 for a in parts)
        ][:12]
        return parts

    def stable(self, cams, *parts):
        for p in parts:
            if p is None or p not in self.uncertain:
                continue
            if getattr(p, "pin", False):
                if not pin.repeats(cams, p):
                    return False
                continue
            if hasattr(p, "arc"):
                a = recover(cams, p.arc)
            else:
                a = fit(cams, p.c)
            if not a or a.f != p.f:
                return False
            # Reacquire to within half of the lateral capture allowance.
            if np.linalg.norm(p.xy - a.xy) > 4.5 or p.r[:, 2] @ a.r[:, 2] < 0.91:
                return False
        return True

    def choose(self, parts):
        def rank(p):
            return (
                3 * (p in self.uncertain)
                + 6 * p.retry
                + p.err
                + abs(p.c[0]) / 500
                + max(0, abs(p.c[1]) - 148) / 60
                + (0 if p.up else 8 + max(0, p.theta - 90) * 0.07 - min(0.45, p.margin))
            )

        ordered = sorted(
            [p for p in parts if self.attempts(p) < min(5, 2 + self.round)], key=rank
        )
        bases = (
            [self.base] if self.base else [p for p in ordered if p.f == "base" and p.up]
        )
        want = KEYS[2:] if self.body else ["scarf"]
        targets = [p for p in ordered if p.f in want]
        # A weak runner-up needs an independent exposure and a geometric
        # consensus. Do not invent the missing part or grab by a class count.
        if not targets:
            pairs = [
                (p, a)
                for p in ordered
                for a in self.alternates.get(p, [])
                if a.f in want
            ]
            for p, a in sorted(pairs, key=lambda t: t[1].err):
                if self.attempts(a) < 2:
                    parts[parts.index(p)] = a
                    self.uncertain.append(a)
                    targets.append(a)
                    bases = [q for q in bases if q is not p]
                    break
        # No head prerequisite for torso work. Never grasp a weak alternative
        # just to complete a set. Stage the stronger object of a compatible pair first.
        if not targets:
            if not self.body:
                for p in ordered:
                    if p.f in KEYS[2:] and not p.up and p.err < 1.3 and bases:
                        m = self.plan(p, parts, self.towers)
                        if m:
                            return m, None
            return
        carry = self.towers + ([self.base.xy] if self.base else [])
        for b in bases:
            # Keep access to neighbours: after the body is placed the full
            # column becomes a protected obstacle, even for an adjacent head.
            if not self.base and any(
                a is not b and np.linalg.norm(a.xy - b.xy) < 92 for a in parts
            ):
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
            if p.up and not self.round and abs(p.c[0]) < 400 and abs(p.c[1]) < 155:
                continue
            m = self.plan(p, parts, carry, relocate=True)
            if m:
                return m, None

    def verify(self, cams, m, base):
        f = m.p.f
        pred = np.r_[base.xy, HEIGHT[f] + (44 if f == "scarf" else 86)]
        seat = (f, pred, m.r)
        measurements = []
        for i in range(3):
            if i:
                cams = self.robot.fresh(0.22)
            d = check(cams, *seat)
            print("seat", d)
            if seated(d):
                measurements.append(d[0])
                if (
                    len(measurements) >= 2
                    and np.linalg.norm(measurements[-1] - measurements[-2]) < 2.8
                ):
                    self.moves = 0
                    self.failed = self.failed[-3:]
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

    def survey(self, parts, index):
        # Separate high exposures, reset on every physical change of the scene.
        bot = self.robot
        obstacles = self.towers + ([self.base.xy] if self.base else [])
        w = bot.gap()
        for q in list(poses())[index : index + 2]:
            if self.planner.guard.path(target(Q0, w / 1000), target(q, w / 1000)):
                continue
            if not clear(np.array([Q0, q]), w, parts, obstacles):
                continue
            bot.arm([q])
            extra = bot.fresh(0.13)
            self.more.append(next(c for c in extra if c.key == "wrist"))
            bot.arm([Q0])
            print("survey", index, len(self.more))
        return bot.fresh() + self.more

    def build(self):
        bot = self.robot
        cams = bot.fresh(1.6)
        self.more = []
        while bot.o["time"] < 402:
            if self.body and not seated(check(cams, *self.body)):
                cams = bot.fresh(0.25)
                if not seated(check(cams, *self.body)):
                    print("support moved")
                    self.towers.append(self.base.xy)
                    self.base = self.body = None
            parts = bot.compute(self.scan, cams)
            print("scan", round(bot.o["time"], 2), len(self.towers), parts)
            decision = bot.compute(self.choose, parts)
            if not decision or (
                self.moves
                and self.moves % 5 == 0
                and not self.round
                and not decision[0].insert
            ):
                if (
                    not parts
                    and self.round >= 1
                    and not self.base
                    and not self.memory
                    and self.confirmed
                ):
                    break
                if self.round >= 3 or bot.o["time"] > 381:
                    break
                cams = self.survey(parts, [4, 0, 2][self.round])
                self.round += 1
                continue
            m, base = decision
            print("move", m)
            bot.tick()
            if m.p in self.uncertain or (base is not None and base in self.uncertain):
                repeat = bot.fresh() + self.more
                if not bot.compute(self.stable, repeat, m.p, base):
                    print("pose unconfirmed", m.p)
                    self.failed.append((m.p.f, m.p.xy))
                    cams = repeat
                    continue
            if (
                bot.o["time"] + transfer_time(m.q) > 420
                or max(abs(bot.o["q"] - Q0)) > 0.003
            ):
                break
            self.moves += 1
            self.memory = [
                c
                for c in self.memory
                if np.linalg.norm(c - m.p.xy) > 48
                and (base is None or np.linalg.norm(c - base.xy) > 48)
            ]
            self.more = []
            self.round = 0
            held = bot.execute(m)
            cams = bot.fresh()
            if not held:
                self.failed.append((m.p.f, m.p.xy))
                print("no grip")
            elif m.insert:
                cams = self.verify(cams, m, base)
            else:
                self.planner.recent.append(m.p.xy)
                self.roll = [
                    row
                    for row in self.roll[-4:]
                    if np.linalg.norm(row[1] - m.p.xy) > 50
                ]
                if not m.p.up:
                    self.roll.append((m.p.f, m.goal[:2], m.p.retry + 1, m.p.theta))
                self.memory.insert(0, m.goal[:2])
                p = fit(cams, np.r_[m.goal[:2], HEIGHT[m.p.f]], [m.p.f])
                if p and not p.up and m.p.f in KEYS[2:]:
                    # Side and top are easily confused on the round heads. Require
                    # a second, 3-D contour test before accepting the vertical fit.
                    a = fit(
                        cams, np.r_[m.goal[:2], HEIGHT[m.p.f]], [m.p.f], upright=True
                    )
                    if (
                        a
                        and a.err < p.err + 0.35
                        and np.linalg.norm(a.xy - m.goal[:2]) < 16
                    ):
                        d = check(cams, a.f, a.c, a.r)
                        if d and d[1] > 0.82 and np.linalg.norm(d[0]) < 2.4:
                            p = a
                print("stage", p)
                if (
                    p
                    and p.n >= 2
                    and p.err < 2.45
                    and p.up
                    and np.linalg.norm(p.xy - m.goal[:2]) < 26
                ):
                    self.staged = p
                else:
                    self.failed.append((m.p.f, m.p.xy))
                    # A part can roll at the new site after release. Avoid
                    # repeating a failed approach there with the same angle.
                    if (
                        not m.p.up
                        and m.r[2, 2] > 0.72
                        and p
                        and p.theta >= m.p.theta - 8
                    ):
                        self.failed.append((m.p.f, m.goal[:2]))
        if self.confirmed:
            cams = bot.fresh(0.5)
            print("final", [seated(check(cams, *s)) for s in self.confirmed])


def run(env):
    try:
        Builder(Robot(env)).build()
    except Stop as ex:
        print("stop", ex)
