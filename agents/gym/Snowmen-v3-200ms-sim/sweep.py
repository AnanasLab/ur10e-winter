"""Bound the progression of position targets at Gym cadence, not servo ticks."""

import numpy as np
from arm import fk
from sdk import specification

# The trajectory clock can advance by at most one decision per accepted step.
PERIOD = 1.0 / specification()["clock"]["observation_hz"]


def advance(dt):
    return min(PERIOD, max(0.0, dt))


class Sweep:
    def __init__(self, path, near=False):
        self.q = np.asarray(path)
        dq = np.diff(self.q, axis=0)
        probe = self.q[:-1, None] + dq[:, None] * np.linspace(0, 1, 7)[None, :, None]
        j = fk(probe.reshape(-1, 6))[1][:, :3].reshape(-1, 7, 3, 6)
        ds = np.linalg.norm((j @ dq[:, None, :, None])[..., 0], axis=2).max(1)
        # Seconds at the nominal cruise rate, parameterized segment by segment.
        rate, tip = (0.16, 0.065) if near else (0.39, 0.190)
        dur = np.maximum(np.max(abs(dq), axis=1) / rate, ds / tip)
        self.knots = np.r_[0, np.cumsum(np.maximum(1e-5, dur))]
        self.length = self.knots[-1]
        self.ramp = min(1.0, self.length)
        self.scale = max(1.0, 1.62 / (self.length + self.ramp))
        self.total = (self.length + self.ramp) * self.scale

    def seconds(self):
        return PERIOD * np.ceil(self.total / PERIOD)

    def at(self, t):
        if t >= self.total:
            return self.q[-1]
        # Integral of a half cosine: zero speed and acceleration at both ends.
        r = self.ramp
        u = min(t, self.total - t) / self.scale
        d = (u - r / np.pi * np.sin(np.pi * u / r)) * 0.5 if u < r else u - r * 0.5
        if t > self.total * 0.5:
            d = self.length - d
        i = min(len(self.q) - 2, np.searchsorted(self.knots, d, side="right") - 1)
        f = (d - self.knots[i]) / (self.knots[i + 1] - self.knots[i])
        return self.q[i] + f * (self.q[i + 1] - self.q[i])


def transfer_time(q):
    # Full profile with closure, release, feedback, and time for a final check.
    paths = [
        (q[:2], False),
        (q[1:4], True),
        (q[3:5], True),
        (q[4:6], True),
        (q[5:7], False),
        (q[6:9], True),
        (q[8:11], True),
        (q[10:], False),
    ]
    return sum(Sweep(p, near).seconds() for p, near in paths) + 18.0
