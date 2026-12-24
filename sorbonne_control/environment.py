"""One simulation clock. Physics and sensing continue between policy decisions."""

from collections import deque
import json
import math
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sorbonne.model import CAMERAS, RIG, gap, cameras, fk, last
from .control import DT, Controller, target, ACC, SPEED
from .scene import Scene
from .station import DELAYS
from .api import Action, action as normalize_action, validate_observation

_CLOCK = json.loads((Path(__file__).resolve().parents[1] / "sdk/spec.json").read_text())["clock"]
HZ = _CLOCK["controller_hz"]
POLICY_HZ = _CLOCK["observation_hz"]
DEADLINE_S = _CLOCK["deadline_s"]
if HZ * DT != 1:
    raise ValueError("Controller period differs from sdk/spec.json")


def next_policy_time(start, now):
    """First slot strictly after now. Stay on the episode grid after a delay."""
    index = int((now - start) * POLICY_HZ) + 1
    slot = start + index / POLICY_HZ
    # Subtracting a large monotonic origin can round an exact boundary down.
    return slot if slot > now else start + (index + 1) / POLICY_HZ


def due(i, hz):
    return (i * HZ + hz - 1) // hz


class LinearArmTarget:
    """Sample absolute policy targets once per controller tick, before limiting."""

    def __init__(self, q, policy_hz=POLICY_HZ):
        self.steps = due(1, policy_hz)
        self.current = self.end = np.array(q, dtype=float, copy=True)
        self.index = self.steps

    def advance(self, q):
        # A repeated command (including a jaw-only update) must not restart
        # the ramp. An early replacement starts at the last sampled point.
        if not np.array_equal(q, self.end):
            self.start = self.current
            self.end = np.array(q, dtype=float, copy=True)
            self.index = 0
        if self.index < self.steps:
            self.index += 1
            if self.index == self.steps:
                self.current = self.end
            else:
                self.current = self.start + (self.end - self.start) * (self.index / self.steps)
        return self.current


def next_policy_tick(tick, hz=POLICY_HZ):
    """Next decision on the simulation grid, skipping elapsed slots."""
    return due(tick * hz // HZ + 1, hz)


def ticks(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid delay")
    return math.ceil(seconds * HZ - 1e-10)


def validate_path(q, t, expected, start):
    q = np.asarray(q, float)
    t = np.asarray(t, float)
    if (t.ndim!=1 or not 1<=len(t)<=1024 or q.shape!=(len(t),6)
            or not np.isfinite(t).all() or t[0]<0 or t[-1]>420 or np.any(np.diff(t)<=0)):
        raise ValueError("Invalid trajectory")
    for x in q:
        target(x,0.)
    for ref in (expected, q[0] if t[0]==0 else None):
        if ref is not None and (np.shape(ref)!=(6,) or not np.allclose(start,ref,rtol=0,atol=.002)):
            raise ValueError("stale start")
    if t[0]==0:
        q,t = q[1:],t[1:]
    if not len(t):
        raise ValueError("Empty trajectory")
    return [(float(s), a.copy(), 0.) for s,a in zip(t,q)]


def plan(c, points, *, hold_jaw=False):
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
        if hold_jaw: final[6] = initial[6]
        why = c.guard.path(initial, final)
        if why:
            raise ValueError(why)
        for k in range(at + 1, end + 1):
            s = (k - at) / (end - at)
            x = initial + (final - initial) * s * s * (3 - 2 * s)
            u = (x - prev) / DT
            why = c.check_step(prev,v,u)
            if why == "dynamics":
                raise ValueError(f"Speed or acceleration at tick {k}")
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
        camera_hz=POLICY_HZ,
        policy_hz=POLICY_HZ,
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
        self.arm_target = None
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
                        captured = self.scene.capture(*self.scene.exposure(c.frames))
                    self._queue(frame, c.x[:6].copy(), captured)
        return self.observe()

    def _queue(self, stamp, q, captured):
        if self.on_frame:
            self.on_frame(stamp, q, captured["rgb"])
        self.pending.append((stamp, q, captured))
        while self.pending and self.pending[0][0] + self.lag <= self.tick:
            self.latest = self.pending.popleft()

    def _flush_frame(self):
        """Consume the last asynchronous RGB-D exposure exactly once."""
        future, self.future = self.future, None
        if future is not None:
            self._queue(*self.exposure, future.result())

    def _camera(self):
        if not self.scene.cfg.cameras:
            return
        if self.future and self.future.done():
            self._flush_frame()
        if self.tick >= due(self.capture_index, self.camera_hz):
            self.capture_index += 1
            if not self.future and self.capture_enabled:
                c = self.controller
                self.exposure = (self.tick, c.x[:6].copy())
                args = self.scene.exposure(c.frames)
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
        camera_info = {k: dict(size=list(RIG[k]["size"]), depth_size=list(RIG[k]["size"]), K=np.asarray(RIG[k]["K"],float).tolist(),
                              D=np.asarray(RIG[k]["D"],float).tolist(), depth_aligned_to_rgb=True,
                              depth_scale=1.0, T_base_camera=None) for k in self.scene.cfg.cameras}
        if self.latest is None:
            camera_info = {}
            images = {}
            depths = {}
            image = q_image = age = None
        else:
            stamp, q, captured = self.latest
            images = {name: captured["rgb"][name] for name in self.scene.cfg.cameras}
            depths = {name: captured["depth"][name] for name in captured["depth"]}
            image = images[self.scene.cfg.cameras[0]]
            q_image = q.copy()
            pose_cameras = cameras(last(fk(q_image, 0)))
            for name in camera_info:
                camera_info[name]["T_base_camera"] = pose_cameras[name].tolist()
            age = (self.tick - stamp) * DT
        obs = dict(
            image=image,
            images=images,
            depth=depths,
            camera_info=camera_info,
            q=c.x[:6].copy(),
            dq=c.v[:6].copy(),
            gripper_width=min(gap(c.frames), 0.14),
            q_image=q_image,
            image_age=age,
            time=self.tick * DT,
            motion_blocked=self.blocked,
        )
        return validate_observation(obs, self.scene.cfg.cameras)

    def cancel(self):
        self.goal = None
        self.arm_target = None
        self.path.clear()

    def set_target(self, q_target, gripper_width):
        self.goal = target(q_target, gripper_width)
        self.path.clear()

    def follow_trajectory(self, points):
        validated = plan(self.controller, points)
        self.path = validated
        self.goal = None
        self.arm_target = None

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
                why = c.check_step(c.x, c.v, u)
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
                if self.arm_target is None:
                    self.arm_target = LinearArmTarget(old[:6], self.policy_hz)
                g = self.goal.copy()
                g[:6] = self.arm_target.advance(g[:6])
                if self.scene.pinched and g[6] > old[6]:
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

    def step_action(self, value, *, elapsed=0.0):
        """Apply one validated Action. Finish is handled by the episode runner."""
        command = normalize_action(value)
        if command.finish:
            raise ValueError("finish is only valid through the episode runner")
        return self.step(command.q_target, command.gripper_width, elapsed=elapsed)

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
