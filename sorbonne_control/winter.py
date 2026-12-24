"""Independent 500 Hz scoring, including final hold and secondary alignment."""

from itertools import combinations
import numpy as np
from .winter_layout import generate
from sorbonne.winter import PIN_HEIGHT_MM, SEAT_MM, BORE_RADIUS_MM, BORE_DEPTH_MM, STAR_MAX_TILT_DEG
from .scoring import assess_stop, outcome, active_pairs
from sorbonne.model import table_pose


# Include exactly 20 degrees even after a one-ULP rotation round trip.
STAR_MIN_UP = np.nextafter(np.cos(np.deg2rad(STAR_MAX_TILT_DEG)), -np.inf)


class Winter:
    DEFAULT_LIMIT_S = 420
    profile = "snowmen-scatter-v2"
    terminal = False
    success_at = error = None
    lift = 0.0

    def __init__(self, mode, seed, **options):
        self.mode, self.seed = mode, seed
        self.specs = generate(mode, seed, **options)
        self.names = [
            s["name"] for s in self.specs if s["name"].startswith(("ball", "base"))
        ]
        self.points = dict.fromkeys(self.names, 1)
        if mode == "ornaments":
            self.names.append("star")
            self.points["star"] = 3
            self.profile = "ornaments-floor-v9"
        self.limit_s = self.DEFAULT_LIMIT_S

    def props(self):
        return self.specs

    def update(self, env):
        pass

    def attach(self, env):
        self.elapsed = 0
        self.active = {}
        self.freeze = None
        self.events = []
        self.links = set(env.controller.frames)
        self.spec = env.scene.specs
        self.balls = [k for k, s in self.spec.items() if s.get("form") == "ornament"]
        self.cups = {k for k, s in self.spec.items() if s.get("form") == "hanger"}
        self.allowed = {
            tuple(sorted(pair))
            for pair in combinations([*self.spec, *self.links, "working_surface"], 2)
            if any(k in self.spec for k in pair)
        }
        env.scene.monitor = self.substep
        self.substep(env.scene.truth, initial=True)

    def judge(self, truth):
        objects = truth["objects"]
        contacts = {x: set() for x in self.spec}
        for a, b in active_pairs(truth):
            if a in contacts:
                contacts[a].add(b)
            if b in contacts:
                contacts[b].add(a)
        P = {k: v["pose"] for k, v in objects.items()}
        self.reasons = {}
        scores = {}
        if self.mode == "ornaments":
            # The upward branch has its own collider, unlike the lateral boughs.
            # World +Z opposes gravity. The local +Z axis points from the
            # open bell towards the upper ray. Inverted stars fail as well.
            touching = contacts["star"]
            if "leader" not in touching:
                self.reasons["star"] = ["no_leader_contact"]
            elif touching & self.links:
                self.reasons["star"] = ["robot_contact"]
            elif not P["star"][2, 2] >= STAR_MIN_UP:
                self.reasons["star"] = ["star_tilt"]
            else:
                scores["star"] = ("star", "leader")
            for k in self.balls:
                if contacts[k] & self.cups:
                    scores[k] = (k,)
                else:
                    self.reasons[k] = ["no_cup_contact"]
        else:
            up = table_pose()[:3, 2]

            def inserted(lower, upper):
                # A contacting pile is not a snowman. Check that the tip of
                # the actual pin is in the next piece's bore, using CAD sizes.
                A, B = P[lower], P[upper]
                z = (SEAT_MM[self.spec[lower]["form"]] + PIN_HEIGHT_MM) / 1000
                tip = A[:3, 3] + z * A[:3, 2]
                local = B[:3, :3].T @ (tip - B[:3, 3])
                return (0 < local[2] < BORE_DEPTH_MM / 1000
                        and local[:2] @ local[:2] <= (BORE_RADIUS_MM / 1000)**2
                        and B[:3, 2] @ up > 0 and (B[:3, 3]-A[:3, 3]) @ up > 0)

            used = set()
            for a in self.names:
                if "working_surface" not in contacts[a] or P[a][:3, 2] @ up <= 0:
                    self.reasons[a] = ["base_not_standing"]
                    continue
                for b in sorted(contacts[a] - used):
                    if not b.startswith("body") or not inserted(a, b):
                        continue
                    for c in sorted(contacts[b] - used):
                        if c.startswith("head") and inserted(b, c):
                            scores[a] = (a, b, c)
                            used.update((b, c))
                            break
                    if a in scores:
                        break
                if a not in scores:
                    self.reasons[a] = ["incomplete"]
        return scores

    def substep(self, truth, initial=False):
        self.elapsed += int(not initial)
        now = self.judge(truth)
        for k in list(self.active):
            if now.get(k) != self.active[k][0]:
                self.events.append([self.elapsed, "lost", k])
                del self.active[k]
        for k, parts in now.items():
            if k not in self.active:
                self.active[k] = (parts, self.elapsed)
                self.events.append([self.elapsed, "joined", k])
        if self.freeze is not None:
            for k in list(self.freeze):
                if self.active.get(k) != self.freeze[k]:
                    del self.freeze[k]

    def finish(self, env, status="finished"):
        before = env.tick
        self.freeze = self.active.copy() if assess_stop(status) else {}
        env.stop()
        env.advance(250)
        env.scene.monitor = None
        counted = list(self.freeze)
        times = {k: t / 500 for k, (_, t) in self.freeze.items()}
        aligned = []
        if self.mode == "snowmen":
            O = env.scene.truth["objects"]
            for (a, b, c), _ in self.freeze.values():
                angles = []
                for x in (a, c):
                    Z = O[b]["pose"][:3, :3].T @ O[x]["pose"][:3, :3]
                    angles.append(abs(np.degrees(np.arctan2(Z[0, 1], Z[1, 1]))))
                if max(angles) <= 20:
                    aligned.append(a)
        return dict(
            mode=self.mode,
            seed=self.seed,
            status=status,
            stop_tick=before,
            score=sum(self.points[k] for k in counted),
            maximum=sum(self.points.values()),
            points_by_object={k: self.points[k] for k in counted},
            outcome=outcome(len(counted), len(self.names)),
            success=len(counted) == len(self.names),
            counted=counted,
            completed_s=times,
            score_time_s=max(times.values(), default=self.limit_s),
            alignment_fraction=len(aligned) / len(counted)
            if self.mode == "snowmen" and counted
            else None,
            aligned=aligned,
            events_500hz=self.events,
            reasons={
                k: self.reasons.get(k, ["not_continuous_at_finish"])
                if assess_stop(status)
                else [status]
                for k in self.names
                if k not in counted
            },
        )
