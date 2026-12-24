"""A single policy for a stream of RGB observations and measured joint feedback."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque
import json, time, traceback
import numpy as np
from perception import Vision
from world import World
from plan import Planner, HOME
from arm import center
from recovery import retreat
from look import viewpoint
from crown import Survey


def dump(obj):
    return json.dumps(obj, default=lambda v: v.tolist(), ensure_ascii=False)


class Executor:
    def __init__(self):
        self.steps = deque()
        self.goal = None
        self.plan = None
        self.stage = None
        self.holding = False
        self.success = False
        self.t0 = 0.0
        self.log = lambda *a, **k: None
        self.error = None

    def load(self, plan, t):
        self.plan = plan
        self.steps = deque(plan.steps)
        self.success = False
        self.error = None
        self.stage = None
        self.holding = False
        self.t0 = t
        self.start = t
        self.recovering = False
        self.visited = []
        self.start_q = None
        self.stall_attempts = 0

    def limits(self, step):
        return (
            (0.0007, 0.012)
            if step.phase in ("pick", "place", "grip", "release", "observe")
            else (0.002, 0.045)
        )

    def advance(self, obs):
        now = obs["time"]
        w = obs["gripper_width"]
        if self.start_q is None:
            self.start_q = obs["q"].copy()
        while self.steps:
            a = self.steps[0]
            phase = a.phase
            if (
                self.holding
                and not self.recovering
                and phase in ("lift", "carry", "lower", "insert", "place")
                and w < max(0.011, self.plan.grip.width * 0.5)
            ):
                self.holding = False
                self.retrace(obs, "lost")
                continue
            err = np.max(abs(a.q - obs["q"]))
            v = np.max(abs(obs["dq"]))
            if self.stage is not a:
                self.stage = a
                self.start = now
                self.settled = None
                self.best_error = err
                self.quiet_since = None
                self.last_progress = now
                self.last_width = w
                self.stall_attempts = 0
                self.log("phase", phase=phase, w=w, cmd=a.width, t=now)
            if err < self.best_error - 0.0008:
                self.best_error = err
                self.quiet_since = None
                self.last_progress = now
            if abs(self.last_width - w) > 0.00035:
                self.last_width = w
                self.last_progress = now
            if v > 0.003 or self.last_progress == now:
                self.quiet_since = None
            elif self.quiet_since is None:
                self.quiet_since = now
            tol, speed = self.limits(a)
            reached = err < tol and v < speed
            quiet = 0.0 if self.quiet_since is None else now - self.quiet_since
            if not reached and quiet > 0.43 and err < 0.003 and v < speed:
                # Servo following error is meaningful at the fingers, in metres.
                delta = center(obs["q"], a.nominal) - center(a.q, a.nominal)
                reached = np.linalg.norm(delta) < (0.0015 if tol < 0.001 else 0.003)
            if phase == "grip":
                # Contact may stop the motor at any position. Observe the plateau.
                reached &= now - self.start > 0.16 and now - self.last_progress > 0.09
            elif a.width > 0:
                open_enough = abs(a.width - w) < 0.0018
                if quiet > 0.43 and phase in ("pick", "release", "return-release"):
                    open_enough |= w >= self.plan.grip.width + 0.005
                reached &= open_enough or (
                    now - self.last_progress > 0.30
                    and phase not in ("pick", "release", "return-release")
                )
            if (
                phase in ("carry", "transit")
                and len(self.steps) > 1
                and self.steps[1].phase == phase
            ):
                reached = err < 0.025
            if not reached:
                self.settled = None
            elif self.settled is None:
                self.settled = now
            if self.settled is None or now - self.settled < a.settle - 1e-6:
                # A late observation or slow servo is not a failed motion. Only
                # react to a measured plateau over multiple fresh samples.
                if self.quiet_since is not None and now - self.quiet_since > (
                    0.62 if obs.get("motion_blocked") else 1.25
                ):
                    return self.stall(obs)
                return a.q, a.width
            self.steps.popleft()
            self.visited.append(a)
            if phase == "slide":
                self.success = True
            if phase == "grip":
                self.holding = w >= max(0.011, self.plan.grip.width * 0.52)
                self.log("contact", width=w, holding=bool(self.holding), t=now)
                if not self.holding:
                    self.retrace(obs, "empty")
            if phase == "return-release":
                self.holding = False
            if phase == "release":
                self.success = bool(self.holding)
                self.holding = False
        return None

    def retrace(self, obs, why):
        self.recovering = True
        self.error = why
        ret = retreat(self.plan, self.visited, obs, self.holding, start_q=self.start_q)
        self.steps = deque(ret)
        self.log(
            "retry",
            t=obs["time"],
            reason=why,
            phase=self.stage.phase if self.stage else None,
            withdrawal=len(ret),
            loaded=bool(self.holding),
        )

    def stall(self, obs):
        self.quiet_since = None
        self.stall_attempts += 1
        self.log("blocked", phase=self.stage.phase, t=obs["time"], loaded=bool(self.holding))
        if not self.recovering and not self.success:
            self.retrace(obs, "blocked")
            return self.advance(obs)
        # Split a blocked simultaneous return into a motion at the current
        # aperture and a change of aperture, on the same checked segment.
        q = obs["q"]
        w = min(0.14, max(0.0, obs["gripper_width"]))
        self.last_progress = obs["time"]
        if self.holding:
            return self.stage.q, self.stage.width
        if self.stall_attempts == 1:
            if np.max(abs(q - self.stage.q)) > 0.003:
                return self.stage.q, w
            return q.copy(), self.stage.width
        # No payload remains. Use the measured pose for a fresh camera fix
        # and a new path instead of repeatedly commanding the same blockage.
        self.error = self.error or "withdraw-blocked"
        self.steps.clear()
        self.log("observe_here", t=obs["time"], q=q)
        return None


class Pilot:
    def __init__(self, model=None, *, limit=420.0, moves=0, journal=None, threaded=True):
        self.vision = Vision(model, temporal=True)
        self.planner = Planner()
        self.world = World()
        self.survey = Survey()
        self.executor = Executor()
        self.executor.log = self.log
        self.pending = None
        self.limit = limit
        self.n = moves
        self.last_time = -1.0
        self.pool = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene") if threaded else None
        )
        self.logpath = Path(journal) if journal else None
        self.retries = 0
        self.done = False
        self.start = None
        self.phase = "look"
        self.command = None
        self.after_view = None
        self.view_started = None
        self.min_stamp = -float("inf")

    def log(self, event, **d):
        if self.logpath is not None:
            with self.logpath.open("a") as f:
                f.write(dump(dict(event=event, **d)) + "\n")

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.planner.close()

    def think(self, obs):
        q_img = obs.get("q_image")
        if q_img is None:
            q_img = obs["q"]
        seen = self.vision.detect(obs["images"], q_img, obs.get("camera_q"))
        self.world.update(seen)
        w = self.world
        if w.slide_result:
            self.log("slide_result", t=obs["time"], **w.slide_result)
        self.survey.finish(w, seen, self.log)
        if self.survey.origin is not None:
            back = self.survey.depart(self.planner.arm, w, obs["q"], obs["gripper_width"])
            if back is not None:
                return "survey", back
        self.log(
            "look",
            t=obs["time"],
            seconds=seen.sec,
            cameras=seen.names,
            n=len(seen.gifts),
            goal=None if not w.goal else [w.goal.mode, *w.goal.xy],
            clearance=w.goal.clearance if w.goal and w.goal.mode == "tree" else None,
            measured_clearance=seen.goal.clearance
            if seen.goal and seen.goal.mode == "tree"
            else None,
            gifts=[
                [o.uid, *o.xy, o.height, *o.size, o.yaw, o.kind, o.confidence, o.views]
                for o in w.objects
            ],
            in_zone=[o.uid for o in w.bases],
            hidden=list(w.hidden),
        )
        if len(seen.names) < 2:
            return "incomplete-views", None
        if not w.goal or w.improve_view or (seen.goal and w.provisional is not None):
            return "no_goal", None
        if w.pending_nudge is not None:
            from nudge import after_release
            started = time.monotonic()
            plan = after_release(self.planner, w, seen, obs["images"], obs["q"],
                                 obs["gripper_width"], self.log, obs.get("camera_q"))
            if plan:
                self.log("search", t=obs["time"], plan=plan.summary(), skips=[], sec=time.monotonic()-started)
                return "move", plan
        if w.packed:
            return "packed", None
        if not seen.gifts and not w.objects:
            return "empty", None
        if not seen.gifts:
            return "unseen", None
        view = self.survey.start(self.planner, w, obs["q"], obs["gripper_width"], seen, self.log)
        if view is not None:
            return "survey", view
        start = time.monotonic()
        self.planner.round = self.retries
        p = self.planner.choose(
            w,
            obs["q"],
            obs["gripper_width"],
            budget=min(
                14.0,
                5.0 + 3 * self.retries,
                max(
                    0.01,
                    self.limit
                    - (obs["time"] - (self.start if self.start is not None else obs["time"]))
                    - 8,
                ),
            ),
            explore=self.retries > 0,
        )
        self.log(
            "search",
            t=obs["time"],
            sec=time.monotonic() - start,
            skips=self.planner.reasons.most_common(6),
            plan=p.summary() if p else None,
        )
        return ("move" if p else "no_path"), p

    def view_command(self, step, t, after=None):
        self.view_started = t
        self.after_view = after
        self.view_settled = None
        self.phase = "view"
        self.command = (step.q, step.width)
        self.log("viewpoint", t=t, q=step.q, after=after)
        return self.command

    def watch_view(self, obs):
        q, now = obs["q"], obs["time"]
        error = float(np.max(np.abs(q - self.command[0])))
        still = np.max(np.abs(obs["dq"])) < 0.012
        if still and error < 0.001:
            if self.view_settled is None:
                self.view_settled = now
            if now - self.view_settled < 0.1:
                return self.command
        elif still and (obs.get("motion_blocked") or now - self.view_started > 3.0):
            self.command = (q.copy(), self.command[1])
            self.log("view_rest", t=now, error=error)
        else:
            self.view_settled = None
            return self.command
        if self.after_view:
            return self.finish(self.after_view, now)
        self.min_stamp = now - 0.015
        self.phase = "look"
        return self.command

    def finish(self, why, now):
        self.log(
            "finish", t=now, reason=why, moves=self.world.moves, estimated=len(self.world.bases)
        )
        self.done = True
        return {"finish": True}

    def tick(self, obs):
        t = obs["time"]
        if self.start is None:
            self.start = t
        self.last_time = t
        if self.done:
            return {"finish": True}
        if self.command is None:
            self.command = (obs["q"].copy(), min(0.14, max(0.0, obs["gripper_width"])))
        if self.phase == "view":
            return self.watch_view(obs)
        if self.phase == "act":
            cmd = self.executor.advance(obs)
            if cmd is not None:
                self.command = cmd
                return cmd
            self.world.predict(self.executor.plan, self.executor.success, self.executor.error)
            self.log("moved", t=t, release=self.executor.success, issue=self.executor.error)
            self.phase = "look"
            self.pending = None
            self.min_stamp = t - 0.025
            if self.executor.error:
                self.command = (obs["q"].copy(), min(0.14, max(0.0, obs["gripper_width"])))
            else:
                self.command = (HOME, 0.026)
            if self.n and self.world.moves >= self.n:
                return self.finish("move_limit", t)
        if t - self.start > self.limit - 8.0:
            return self.finish("budget", t)
        if self.pending is not None:
            if not self.pending.done():
                return self.command
            try:
                status, p = self.pending.result()
            except Exception:
                self.log("observer_error", trace=traceback.format_exc())
                status, p = "observer_error", None
            self.pending = None
        else:
            if not obs.get("images") or t - (obs.get("image_age") or 0) < self.min_stamp:
                return self.command
            if self.pool:
                self.pending = self.pool.submit(self.think, obs)
                return self.command
            status, p = self.think(obs)
        if status == "survey":
            return self.view_command(p, t)
        if p is None:
            # A missing observation is temporary. A failed search calls for a
            # different baseline, followed by a regrasp search if still blocked.
            self.min_stamp = t
            if status in ("no_goal", "empty", "incomplete-views", "observer_error"):
                return self.command
            self.retries += 1
            complete = status == "packed" or (
                self.retries >= 3 and (not self.world.goal or self.world.goal.mode != "tree")
            )
            if self.world.goal and (complete or status in ("no_path", "unseen")):
                view = viewpoint(
                    self.planner,
                    self.world,
                    obs["q"],
                    obs["gripper_width"],
                    self.retries - 1,
                    home=complete,
                )
                if view:
                    return self.view_command(
                        view, t, status if complete and status != "unseen" else None
                    )
            if complete and status == "unseen":
                self.retries = 0
                return self.command
            if complete:
                return self.finish(status, t)
            return self.command
        self.phase = "act"
        self.retries = 0
        self.executor.load(p, t)
        return self.tick(obs)
