"""One simulation clock. Physics and sensing continue between policy decisions."""

from collections import deque
import math
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sorbonne.model import CAMERAS, gap
from .control import DT, Controller, target, ACC, SPEED
from .scene import Scene
from .station import DELAYS

HZ = 125


def due(i, hz):
    return (i * HZ + hz - 1) // hz


def ticks(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid delay")
    return math.ceil(seconds * HZ - 1e-10)


def plan(c, points):
    """Time (s), q (rad), width (m). Cubic rest-to-rest segments, sampled at 125 Hz."""
    if np.any(c.v):
        raise ValueError("A timed path begins at rest")
    prev = c.x.copy()
    initial = prev.copy()
    v = np.zeros(7)
    at = 0
    queue = deque()
    for t, q, w in points:
        end = ticks(t)
        if end <= at:
            raise ValueError("Trajectory times must increase by at least one tick")
        final = target(q, w)
        why = c.guard.path(initial, final)
        if why:
            raise ValueError(why)
        for k in range(at + 1, end + 1):
            s = (k - at) / (end - at)
            x = initial + (final - initial) * s * s * (3 - 2 * s)
            u = (x - prev) / DT
            if (
                np.any(abs(u) > SPEED + 1e-9)
                or np.any(abs(u - v) > ACC * DT + 1e-9)
                or not c.guard.speed_ok(prev, u)
            ):
                raise ValueError(f"Speed or acceleration at tick {k}")
            why = c.braking_path(prev, u)
            if why:
                raise ValueError(f"Stop at tick {k}: {why}")
            queue.append(u)
            v, prev = u, x
        initial = final
        at = end
    if not queue or np.any(abs(v) > ACC * DT + 1e-9):
        raise ValueError("Missing or infeasible final stop")
    queue.append(np.zeros(7))
    return queue


class Env:
    def __init__(
        self,
        *,
        engine="isaac",
        quality="rtx-speed",
        views=CAMERAS,
        seed=0,
        camera_hz=15,
        policy_hz=15,
        camera_delay=None,
        command_delay=0.0,
        on_tick=None,
        on_frame=None,
        asynchronous_camera=False,
    ):
        for hz in (policy_hz, camera_hz):
            if type(hz) != int or not 1 <= hz <= HZ:
                raise ValueError("Expected integer clock in 1..125")
        self.policy_hz, self.camera_hz = policy_hz, camera_hz
        views = (views,) if isinstance(views, str) else tuple(views)
        if len(set(views)) != len(views) or not set(views) <= set(CAMERAS):
            raise ValueError("camera names")
        # One exposure, one q_image. Changing the primary view must not
        # make frames from a slower camera available before their arrival.
        if camera_delay is None:
            camera_delay = max((DELAYS[k] for k in views), default=0.0)
        self.lag = ticks(camera_delay)
        if quality == "off":
            self.lag = 0
        self.command_delay = command_delay
        ticks(command_delay)
        self.on_tick, self.on_frame = on_tick, on_frame
        self.controller = Controller()
        self.scene = Scene(engine, quality, views, seed)
        self.pool = (
            ThreadPoolExecutor(1)
            if asynchronous_camera and self.scene.cfg.cameras
            else None
        )
        self.capture_enabled = True
        self.future = None
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.pool:
            self.pool.shutdown(wait=True)
        try:
            self.scene.close()
        finally:
            self.controller.close()

    def reset(self, objects=()):
        if self.closed:
            raise RuntimeError("Environment is closed")
        if self.future:
            self.future.result()
        self.future = None
        c = self.controller
        c.reset()
        self.scene.reset(objects, c)
        self.goal = None
        self.path = deque()
        self.tick = self.decision = 0
        self.capture_index = 1
        self.blocked = False
        self.pending = deque()
        self.timing = []
        self.active = set()
        self.contact_events = []
        # The robot is at rest during camera warm-up. Expose a real pre-roll
        # image at t=0 instead of inventing a zero-latency first capture.
        self.latest = None
        if self.scene.cfg.cameras:
            for i in range(math.ceil(self.lag * self.camera_hz / HZ), -1, -1):
                frame = -due(i, self.camera_hz)
                if i == 0 or frame + self.lag > 0 or self.latest is None:
                    if self.latest is None:
                        rgb = self.scene.capture(c.frames, self.scene.truth["objects"])
                    self._queue(frame, c.x[:6].copy(), rgb)
        return self.observe()

    def _queue(self, stamp, q, rgb):
        if self.on_frame:
            self.on_frame(stamp, q, rgb)
        self.pending.append((stamp, q, rgb))
        while self.pending and self.pending[0][0] + self.lag <= self.tick:
            self.latest = self.pending.popleft()

    def _camera(self):
        if not self.scene.cfg.cameras:
            return
        if self.future and self.future.done():
            self._queue(*self.exposure, self.future.result())
            self.future = None
        if self.tick >= due(self.capture_index, self.camera_hz):
            self.capture_index += 1
            if not self.future and self.capture_enabled:
                c = self.controller
                self.exposure = (self.tick, c.x[:6].copy())
                args = (c.frames, self.scene.truth["objects"])
                if self.pool:
                    self.future = self.pool.submit(self.scene.capture, *args)
                else:
                    self._queue(*self.exposure, self.scene.capture(*args))
        while self.pending and self.pending[0][0] + self.lag <= self.tick:
            self.latest = self.pending.popleft()

    def observe(self):
        if self.closed or not hasattr(self, "tick"):
            raise RuntimeError("reset() required")
        c = self.controller
        if self.latest is None:
            images = {}
            image = q_image = age = None
        else:
            stamp, q, rgb = self.latest
            images = {name: rgb[name] for name in self.scene.cfg.cameras}
            image = images[self.scene.cfg.cameras[0]]
            q_image = q.copy()
            age = (self.tick - stamp) * DT
        return dict(
            image=image,
            images=images,
            q=c.x[:6].copy(),
            dq=c.v[:6].copy(),
            gripper_width=gap(c.frames),
            q_image=q_image,
            image_age=age,
            time=self.tick * DT,
            motion_blocked=self.blocked,
        )

    def cancel(self):
        self.goal = None
        self.path.clear()

    def set_target(self, q_target, gripper_width):
        self.goal = target(q_target, gripper_width)
        self.path.clear()

    def follow_trajectory(self, points):
        validated = plan(self.controller, points)
        self.path = validated
        self.goal = None

    def advance(self, n=1, *, deadline=None, keys=None):
        if self.closed:
            raise RuntimeError("Environment is closed")
        c = self.controller
        for _ in range(n):
            start = time.monotonic()
            old = c.x.copy()
            if keys is not None:
                self.cancel()
                c.keys(keys - {"reset"}, pinched=self.scene.pinched, deadline=deadline)
            elif self.path:
                u = self.path.popleft()
                why = c.braking_path(c.x, u)
                if deadline and time.monotonic() >= deadline:
                    why = "deadline"
                if why or (self.scene.pinched and u[6] > 0):
                    self.cancel()
                    c.brake(why or "cancel")
                else:
                    c.commit(u)
            elif self.goal is None:
                c.brake("" if not np.any(c.v) else "cancel")
            else:
                g = self.goal
                if self.scene.pinched and g[6] > old[6]:
                    g = g.copy()
                    g[6] = old[6]
                c.step(g, deadline=deadline)
            checked = time.monotonic()
            planned = c.x[6]
            self.scene.advance(old, c)
            if self.path and planned != c.x[6]:
                self.cancel()
            self.tick += 1
            self.blocked |= c.blocked
            self.timing.append((checked - start, time.monotonic() - start))
            contacts = self.scene.contacts
            for pair in sorted(contacts - self.active):
                self.contact_events.append((self.tick, pair))
            self.active = contacts
            if self.on_tick:
                self.on_tick(self)
            self._camera()

    def stop(self):
        self.cancel()
        while np.any(self.controller.v):
            self.advance()

    def step(self, q_target, gripper_width, *, elapsed=0.0):
        """Virtual time. The previous goal stays live until the new command arrives."""
        g = target(q_target, gripper_width)
        self.blocked = False
        self.advance(ticks(elapsed + self.command_delay))
        self.goal = g
        self.path.clear()
        self.decision = max(self.decision + 1, self.tick * self.policy_hz // HZ + 1)
        self.advance(due(self.decision, self.policy_hz) - self.tick)
        return self.observe()
