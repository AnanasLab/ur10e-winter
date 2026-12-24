"""UR10e observation adapter. No connection or motion is initiated on import/reset.

Timestamps are seconds in a common host clock. A Session is supplied by the
station operator. Unqualified drivers can observe and shadow only.
"""

from collections import deque
from threading import RLock
import numpy as np
from sorbonne.model import fk, last, gap
from .control import target

# Exposure corrections from Sorbonne Game 6 calibration. The receiving
# interface currently provides image arrival time, not exposure timestamps.
DELAYS = {"wrist": 0.0703, "shoulder_down": 0.0655, "left": 0.0673, "right": 0.0805}


def hermite(a, b, t):
    t0, q0, v0 = a
    t1, q1, v1 = b
    if not t0 <= t <= t1 or t1 <= t0:
        raise ValueError("Unbracketed exposure")
    u = (t - t0) / (t1 - t0)
    return (
        (2 * u**3 - 3 * u**2 + 1) * q0
        + (-2 * u**3 + 3 * u**2) * q1
        + (t1 - t0) * ((u**3 - 2 * u**2 + u) * v0 + (u**3 - u**2) * v1)
    )


class Station:
    def __init__(self, *, camera="wrist", executor=None):
        self.camera = camera
        self.executor = executor
        self.lock = RLock()
        self.reset()

    def reset(self):
        with self.lock:
            self.history = deque(maxlen=4096)
            self.frame = self.width = self.origin = None
            self.blocked = False
            self.proposal = None

    def telemetry(self, t, packet):
        """Read a decoded chess-play/live/rtde_state.py sample at host time t."""
        q, v = np.asarray(packet["q"], float), np.asarray(packet["v"], float)
        if q.shape != (6,) or v.shape != (6,) or not np.isfinite(np.r_[q, v, t]).all():
            raise ValueError("Invalid telemetry")
        if not packet["normal"]:
            self.cancel()
            raise RuntimeError("Controller fault")
        with self.lock:
            if self.origin is None:
                self.origin = t
            if self.history and t <= self.history[-1][0]:
                raise ValueError("Unordered telemetry")
            self.history.append((t, q.copy(), v.copy()))

    def gripper(self, packet):
        # POS is feedback. PRE is a request and may differ on contact.
        pos = packet["POS"]
        if not 0 <= pos <= 255 or packet.get("FLT", 0):
            self.cancel()
            raise RuntimeError("Invalid gripper feedback")
        with self.lock:
            self.width = gap(last(fk(np.zeros(6), pos)))

    def image(self, rgb, arrival, *, exposure=None, max_bracket=None):
        t = arrival - DELAYS[self.camera] if exposure is None else exposure
        if t > arrival or not np.isfinite([t, arrival]).all():
            raise ValueError("Invalid camera time")
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected RGB8")
        with self.lock:
            if self.frame and t <= self.frame[0]:
                return False
            h = self.history
            if len(h) < 2 or t < h[0][0] or t > h[-1][0]:
                return False
            for j in range(len(h) - 1, 0, -1):
                if h[j - 1][0] <= t:
                    break
            if max_bracket is not None and h[j][0] - h[j - 1][0] > max_bracket:
                return False
            q = hermite(h[j - 1], h[j], t)
            pixels = rgb.copy()
            pixels.flags.writeable = False
            self.frame = (t, q, pixels, arrival)
            return True

    def observe(self, now=None, *, allow_missing_width=False):
        with self.lock:
            if self.frame is None or (self.width is None and not allow_missing_width):
                raise RuntimeError("Missing image or gripper feedback")
            exposure, q_image, image, arrival = self.frame
            t, q, v = self.history[-1]
            if now is None:
                now = max(arrival, t)
            if now < max(arrival, t):
                raise ValueError("Inconsistent observation time")
            return dict(
                image=image,
                q=q.copy(),
                dq=v.copy(),
                gripper_width=self.width,
                q_image=q_image.copy(),
                image_age=now - exposure,
                time=now - self.origin,
                motion_blocked=self.blocked,
            )

    def set_target(self, q_target, gripper_width):
        target(q_target, gripper_width)
        self.proposal = (np.array(q_target, float), float(gripper_width))
        if self.executor is not None:
            self.executor.set_target(*self.proposal)

    def step(self, q_target, gripper_width):
        if self.executor is None:
            raise RuntimeError("Read-only session. Use set_target to shadow.")
        self.set_target(q_target, gripper_width)
        self.blocked = self.executor.next_observation()
        return self.observe()

    def follow_trajectory(self, points):
        if self.executor is None:
            raise RuntimeError("No qualified station executor")
        return self.executor.follow_trajectory(points)

    def cancel(self):
        self.proposal = None
        if self.executor is not None:
            self.executor.cancel()
