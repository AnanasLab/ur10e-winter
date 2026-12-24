"""Fir • Winter ornaments. A yield is one policy response, not an arrival."""
from itertools import islice
import numpy as np

from hang import AZ, EAST, INSPECT, cap, clearance, contact, correct, drop, grab, stations
from magnets import in_hand, pole, sockets
from motion import Z, blocked, fk, rest, safe
from planner import star_plan
from spheres import evidence, local, spheres, tracks
from vision import cameras, crown, find_star, occupied


class Stop(Exception):
    """Feedback no longer supports continuing the plan."""


class Player:
    def __init__(self):
        self.step = self.play()
        self.phase = 'start'
        self.failed, self.missed = [], []
        self.side = self.rear = None

    def __call__(self, obs):
        self.o = obs
        try:
            if obs['gripper_width'] is None or obs['motion_blocked']:
                raise Stop
            q, width = next(self.step)
            # Encoder feedback at the mechanical stop can exceed the SDK
            # target interval by rounding; never echo it out of range.
            return q, float(np.clip(width, 0, 0.14))
        except (Stop, StopIteration):
            return {'finish': True}

    def go(self, q, width, held=False):
        """Keep the command until stopped at target; do not time the move."""
        start = self.o['time']
        while True:
            yield q, width
            o = self.o
            age, gap = o['time'] - start, o['gripper_width']
            if held and abs(gap - self.w) > 0.005:
                raise Stop
            stopped = max(abs(q - o['q'])) < 0.001 and max(abs(o['dq'])) < 0.002
            jaw = abs(gap - width) < 0.0014 if width else age > 0.95
            if stopped and (held or jaw):
                return
            if age > 6:
                raise Stop

    def fresh(self, delay=0, hold=None):
        """Wait for all cameras, not just another control tick."""
        t = self.o['time'] + delay
        q = self.o['q']
        width = self.o['gripper_width'] if hold is None else hold
        while min(f['capture'] for f in self.o['frames'].values()) < t:
            if self.o['time'] - t > 1.5:
                raise Stop
            yield q, width
        return cameras(self.o)

    def scan(self, site=None):
        self.phase = 'observe'
        views = yield from self.fresh()
        snaps, hints = [], []
        start = views[0].time
        while True:
            ev = [m for c in views if (m := evidence(c, site is None)) is not None]
            if len(ev) < 2:
                return []
            yield rest, 0.075
            if site is None:
                found = spheres(ev, 0.79)
                hints.extend(p for p, score in found if p[1] > 0.08)
                snaps.append([p for p, score in found if score > 1.0])
            else:
                p, score = local(ev, site)
                snaps.append([p] if score > 0.66 else [])
            if views[0].time - start > 3.05:
                break
            while min(f['capture'] for f in self.o['frames'].values()) < views[0].time + 0.26:
                if self.o['time'] - views[0].time > 1.5:
                    raise Stop
                yield rest, 0.075
            views = cameras(self.o)
        yield rest, 0.075
        if site is None:
            self.hints = hints  # Weak detections still count as obstacles on landing.
        elif sum(map(bool, snaps)) * 2 < len(snaps) or not any(snaps[-2:]):
            return []  # May have rolled off. Switch back to a global scan.
        estimates = []
        for p, span, latest in tracks(snaps):
            a = AZ  # A prior, never the final docking measurement.
            if span < 0.004:
                yaw, strength = pole(views, latest)
                if strength >= 0.16:
                    a = (yaw + np.pi) % (2 * np.pi) - np.pi
            estimates.append((p, span, a))
        yield rest, 0.075
        return estimates

    def select(self, items):
        """Prefer one grasp. Otherwise preflight both legs of a transfer."""
        self.phase = 'plan'

        def failures(p):
            return sum(np.linalg.norm(p - b) < 0.047 for b in self.failed)

        items = sorted(items, key=lambda t: t[0][2] + t[1] + failures(t[0]))
        for direct in (True, False):
            for p, span, a in items:
                if self.rear is not None and p[1] < self.rear:
                    continue
                if failures(p) >= (1 if direct else 2):
                    continue
                if direct and (p[1] < 0.091 or abs(a - AZ) > 0.32):
                    continue
                others = [q for q, _, _ in items if q is not p]
                if clearance(p, others) < -0.004:
                    continue
                yield rest, 0.075
                plan = yield from grab(rest, p, a if direct else AZ, span, not direct, others)
                if not plan:
                    continue
                self.p, self.w, self.site = p, 2 * p[2], p
                if direct:
                    return plan
                near = others + [q for q in self.hints if np.linalg.norm(p - q) > p[2] + q[2] - 0.012]
                for put in islice(stations(p, near, plan, self.rear), 3):
                    yield rest, 0.075
                    landing = drop(put, self.w, plan)
                    if landing is None:
                        continue
                    yield rest, 0.075
                    if (yield from grab(rest, put, AZ, 0.013, others=others)):
                        return (yield from self.regrasp(plan, put, landing, others))
        return False  # No usable pair of grasps this scan.

    def regrasp(self, plan, put, landing, others):
        self.site = put
        opening = self.w + 0.025
        if not (yield from self.lift(plan, landing)):
            return
        put[2] = self.w / 2
        for i, q in enumerate([*landing, *landing[::-1]], 8):
            self.phase = f'lift{i}'
            yield from self.go(q, 0 if i < 12 else opening, i < 12)
        yield from self.go(rest, opening)
        yield from self.go(rest, 0.075)
        for p, span, a in (yield from self.scan(put)):
            yield rest, 0.075
            if self.rear is not None and p[1] < self.rear:
                continue
            self.p = p
            retry = yield from grab(rest, p, a if abs(a - AZ) < 0.28 else AZ, span, others=others)
            if retry is not None:
                return retry

    def retreat(self, plan):
        self.failed.append(self.p)
        path, opening, _, _ = plan
        for q in [*path[::-1], rest]:
            yield from self.go(q, opening)

    def lift(self, plan, landing=None):
        path, opening, _, _ = plan
        label = 'take' if landing is None else 'lift'
        # Execute arm and jaw changes separately. A sequential executor
        # otherwise opens only after arriving at the pre-grasp.
        yield from self.go(rest, opening)
        for i, q in enumerate([*path, *path[::-1]]):
            self.phase = f'{label}{i}'
            yield from self.go(q, opening if i < 4 else 0, i > 4)
            if i != 4:
                continue
            # ~1 mm of pad compression vs 5 mm between nominal sizes.
            # Accept a one-step change only for parallel pick and set-down:
            # then the same vertical offset applies at both ends.
            sensed = self.o['gripper_width'] + 0.0011
            size = 0.005 * round(sensed / 0.005)
            match = 0.044 < size < 0.096 and abs(sensed - size) < 0.0019
            if abs(size - self.w) > 0.001:
                match = match and landing is not None and abs(size - self.w) < 0.0051
                if match:
                    match = safe([q, *path[::-1], *landing, landing[-1]],
                                 [opening] + [size] * 8 + [self.w + 0.025])
            if not match:
                yield from self.retreat(plan)
                return False
            self.w = size
        return True

    def inspect(self, origin, predicted):
        views = yield from self.fresh(hold=0)
        tcp = fk(self.o['q'])[0][0]
        return in_hand(views, tcp, origin, predicted)

    def deliver(self, plan):
        if not (yield from self.lift(plan)):
            return
        approach, _, origin, self.beta = plan
        w, far = self.w, self.side is not None
        self.phase = 'inspect'
        yield from self.go(INSPECT, 0, True)
        eye = yield from self.inspect(origin, cap(w, self.beta, origin))
        self.phase = 'seen'
        yield INSPECT, 0
        route = None
        if eye is not None and abs(eye[0] - origin[0]) < 0.34 * (w / 2 + 0.008):
            route = yield from contact(INSPECT, self.cups, self.top, w, eye)
        if route is None:
            # Reverse the checked lift, open over the table, and observe anew.
            for q in approach:
                yield from self.go(q, 0, True)
            yield from self.retreat(plan)
            return
        self.cup, bridge, path = route
        self.phase = 'around'
        for q in bridge:
            yield from self.go(q, 0, True)
        if bridge and abs(path[0][5] - bridge[-1][5]) > 1.1:
            yield from self.go((path[0] + bridge[-1]) * 0.5, 0, True)
        for i, q in enumerate(path):
            self.phase = f'dock{i}'
            yield from self.go(q, 0 if i < 6 else w + 0.025, i < 6)
            if i == 1 and far:
                now = yield from self.inspect(origin, eye)
                if now is not None:
                    yield q, 0
                    correct(path, eye - now, w, bridge[-1])
        self.phase = 'home'
        for q in bridge[::-1] or [rest]:
            yield from self.go(q, w + 0.025)
        stayed = yield from self.verify(self.cup - (w / 2 + 0.008) * Z, w / 2, far)
        self.cups = [(p, s) for p, s in self.cups if np.linalg.norm(p - self.cup) > 0.04]
        if not stayed and max(self.scores) < 0.18 and all(np.linalg.norm(p - self.cup) > 0.04 for p in self.missed):
            # At most one retry, only if an empty upright cup is observed again.
            self.missed.append(self.cup)
            views = yield from self.fresh(0.25)
            for p, _ in sockets(views, self.top, far):
                if np.linalg.norm(p - self.cup) < 0.006:
                    self.cups.append((p, -2.0))
        if far:
            yield from self.go(rest, 0.075)

    def verify(self, p, radius, far=False, star=False):
        self.scores = []
        for delay in (0.14, 0.45):
            views = yield from self.fresh(delay)
            self.scores.append(occupied(self.side if far else self.empty, views, p, radius))
        if star:
            # The wrist cable can displace an empty cup during the pick.
            # Keep only upright hangers observed again at the original seat.
            upright = sockets(views, self.top)
            self.cups = [(p, s) for p, s in self.cups
                         if any(np.linalg.norm(p - m) < 0.006 for m, _ in upright)]
        self.phase = 'starcheck' if star else 'check'
        yield from self.go(EAST if far else rest, 0.075)
        return min(self.scores) > 0.31

    def play(self):
        self.phase = 'observe'
        self.w = 0.030
        self.empty = yield from self.fresh()
        self.top = crown(self.empty)
        if self.top is None:
            return
        self.cups = sockets(self.empty, self.top)
        yield from self.go(self.o['q'], 0.064)
        pose = find_star(self.empty)
        if pose is None:
            return
        path = yield from star_plan(self.o['q'], *pose, self.top, self.cups)
        if path is None:
            # Untouched star by the front rim. Confine all grasps and
            # handoffs to a separate strip at the back. Allow for the
            # points of the star, the angled tool and the open pads.
            x, y, _ = pose[0]
            if y > -0.13 or x < 0.35:
                return
            self.rear = max(0.10, y + 0.27)
            yield from self.go(rest, 0.075)
            reserve = 55
        else:
            for i, (q, width) in enumerate(path):
                self.phase = f'star{i}'
                yield from self.go(q, 0 if width < 0.04 else width, 4 <= i < 13)
                if i == 3 and abs(self.o['gripper_width'] - self.w) > 0.005:
                    raise Stop
            self.phase = 'home'
            yield from self.go(rest, 0.067)
            # Reserve more time for a complete carry if preceding moves were slow.
            reserve = max(50, self.o['time'] * 3.5)
            if not (yield from self.verify(self.top + 0.108 * Z, 0.052, star=True)):
                return
        for _ in range(13):
            if self.o['time'] + reserve > 420:
                return
            if not self.cups:
                if self.side is not None or blocked(rest, 0.075, EAST, 0.075):
                    return
                self.phase = 'home'
                yield from self.go(EAST, 0.075)
                self.side = yield from self.fresh()
                self.cups = sockets(self.empty + self.side[:2], self.top, True)
                yield from self.go(rest, 0.075)
                if not self.cups:
                    return
            plan = yield from self.select((yield from self.scan()))
            if plan is False:
                return
            if plan:
                yield from self.deliver(plan)


policy = Player()
