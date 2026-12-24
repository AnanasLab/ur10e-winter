"""Wall-paced simulation. A delayed or disconnected client cannot keep driving."""

from threading import Condition, Thread
from time import monotonic
from .control import DT, target
from .environment import Env
import numpy as np


def snapshot(obs):
    return {
        k: v.copy() if isinstance(v, (dict, np.ndarray)) and k != "image" else v
        for k, v in obs.items()
    }


class Realtime:
    def __init__(self, *, heartbeat=0.25, **kwargs):
        if not np.isfinite(heartbeat) or heartbeat <= 0:
            raise ValueError("Heartbeat must be positive")
        self.heartbeat = heartbeat
        self.env = Env(asynchronous_camera=True, **kwargs)
        self.cv = Condition()
        self.thread = None
        self.stopping = False
        self.error = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self, objects=()):
        self._stop()
        self.latest = self.env.reset(objects)
        self.stopping = False
        self.expiry = None
        self.command = self.request = None
        self.error = None
        self.misses = self.expired = self.late_checks = self.interventions = 0
        self.started = monotonic()
        self.thread = Thread(target=self._loop, name="sorbonne-servo")
        self.thread.start()
        return self.observe()

    def _stop(self):
        if self.thread is not None:
            with self.cv:
                self.stopping = True
            self.thread.join()
            self.thread = None
        self._check()

    def close(self):
        try:
            self._stop()
        finally:
            self.env.close()

    def _check(self):
        if self.error:
            raise RuntimeError("Servo exited") from self.error

    def _loop(self):
        env = self.env
        start = self.started
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: False, timeout=max(0, start - monotonic()))
                    now = monotonic()
                    if now >= start + DT:
                        self.misses += int((now - start) / DT)
                        start = now
                    if self.stopping:
                        break
                    if self.expiry and now >= self.expiry:
                        self.expired += 1
                        self.expiry = None
                        self.command = None
                        env.cancel()
                    if self.command is not None and now >= self.command[0]:
                        env.goal = self.command[1]
                        self.command = None
                env.blocked = False
                env.advance(deadline=start + DT)
                if env.controller.why == "deadline":
                    self.late_checks += 1
                self.interventions += int(env.blocked)
                with self.cv:
                    self.latest = env.observe()
                    self.cv.notify_all()
                start += DT
            env.stop()
        except BaseException as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def observe(self):
        with self.cv:
            self._check()
            if self.thread is None:
                raise RuntimeError("reset() required")
            return snapshot(self.latest)

    def cancel(self):
        with self.cv:
            self.expiry = None
            self.command = (monotonic(), None)

    def set_target(self, q_target, gripper_width):
        g = target(q_target, gripper_width)
        with self.cv:
            self._check()
            if not self.thread or self.stopping:
                raise RuntimeError("reset() required")
            now = monotonic()
            self.expiry = now + self.heartbeat
            self.command = (now + self.env.command_delay, g)

    def step(self, q_target, gripper_width):
        with self.cv:
            before = self.interventions
            self.set_target(q_target, gripper_width)
            until = self.latest["time"] + 1 / self.env.policy_hz
            self.cv.wait_for(
                lambda: self.latest["time"] >= until or self.error or self.stopping
            )
            obs = self.observe()
            obs["motion_blocked"] = self.interventions != before
            return obs
