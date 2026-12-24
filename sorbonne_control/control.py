"""Joint servo and continuous geometric checks shared by simulation and replay."""

from pathlib import Path
import ctypes as ct, itertools, math, time
from dataclasses import dataclass
import numpy as np
from sorbonne.proximity import StandProbe
from sorbonne.model import fk, last, ARM, LINKS, Q0, RUBBER_PADS, mat

D = Path(__file__).resolve().parent
P = ct.c_void_p
I = ct.c_int
F = ct.c_double
lib = ct.CDLL(str(D / "guard.so"))
lib.initialize.argtypes = [P, P, I, I, P, P, I, P]
lib.initialize.restype = P
lib.evaluate.argtypes = [P, P, P, F, F, I, P]
lib.evaluate.restype = None
lib.release.argtypes = [P]
lib.release.restype = None
lib.cartesian.argtypes = [P, P, P, I, F, F, F]
lib.cartesian.restype = I
a_table = np.array(ARM["pre_angles"])
A, indices = np.unique(a_table, return_index=True)
indices[0] = indices[1] - 1
assert np.all(np.diff(a_table) >= 0) and np.all(np.diff(indices) == 1)


def pre(a):
    return float(np.interp(a, A, indices))


def poses(x):
    return last(fk(x[:6], pre(x[6])))


def tcp(x):
    return poses(x)["tcp"]


@dataclass(frozen=True)
class MotionProfile:
    """SI units. One reference for participant code, physics and the UR adapter."""
    dt: float = .008
    joint_speed: float = .75
    joint_accel: float = 2.
    joint_brake: float = 2.
    tcp_speed: float = .3
    stand_margin: float = .005
    self_margin: float = .007
    reaction_s: float = .040
    jaw_speed: float = .85
    jaw_accel: float = 3.

    @property
    def joint_step(self):
        return self.joint_speed * self.dt


PROFILE = MotionProfile()
DT = PROFILE.dt
SPEED = np.array([PROFILE.joint_speed] * 6 + [PROFILE.jaw_speed])
ACC = np.array([PROFILE.joint_accel] * 6 + [PROFILE.jaw_accel])
BRAKE = np.array([PROFILE.joint_brake] * 6 + [PROFILE.jaw_accel])
for _array in (SPEED, ACC, BRAKE):
    _array.setflags(write=False)
# Existing model bounds for six angles, and calibrated motor angle for the 2F.
from sorbonne.envelope import LOW, HIGH
MIN = np.r_[LOW, A[0]]
MAX = np.r_[HIGH, A[-1]]


def vector(x):
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.shape != (7,) or not np.isfinite(x).all():
        raise ValueError("Expected 7 finite coordinates")
    return x


# Measured pad separation is nonlinear in drive angle.
_sample = fk(np.tile(Q0, (len(A), 1)), indices)
_gap = np.maximum(
    0,
    np.linalg.norm(
        _sample["left_inner_finger_pad"][:, :3, 3]
        - _sample["right_inner_finger_pad"][:, :3, 3],
        axis=1,
    )
    - 0.0075,
)
assert np.all(np.diff(_gap) < 0)


def target(q, width):
    q = np.asarray(q)
    if q.shape != (6,) or q.dtype.kind not in "ifu" or np.any((q < LOW) | (q > HIGH)):
        raise ValueError("Expected six radians within Winter joint bounds")
    if (
        np.ndim(width) != 0
        or np.asarray(width).dtype.kind not in "ifu"
        or not 0 <= width <= 0.14
    ):
        raise ValueError("Opening outside [0,0.14] metres")
    a = np.interp(width, _gap[::-1], A[::-1])
    return vector(np.r_[q, a])


# Match the physical fully-open command, not the mechanical overtravel limit.
HOME = target(Q0, 0.14)


def decelerate(v):
    u = v.copy()
    ta = max(abs(v[:6])) / BRAKE[0]
    u[:6] *= max(0.0, 1 - DT / ta) if ta > DT else 0.0
    u[6] = np.sign(v[6]) * max(0.0, abs(v[6]) - BRAKE[6] * DT)
    return u


# Peak first and second derivatives of 10s^3 - 15s^4 + 6s^5 on [0,1].
PATH_SPEED = 15 / 8
PATH_ACCEL = 10 / math.sqrt(3)


def approach(error, speed, acc):
    distance = max(abs(error))
    if distance < 1e-14:
        return np.zeros_like(error)
    n = max(1, math.ceil((math.sqrt(1 + 8 * distance / (acc * DT * DT)) - 1) / 2))
    cap = distance / (n * DT) + 0.5 * (n - 1) * acc * DT
    return error * (min(speed, cap) / distance)


def arm_approach(error):
    # Taper the commanded deceleration near a positional goal. For v(d)=C*d^(2/3),
    # |dv/dt| = (2/3)*C^(3/2)*sqrt(v). It reaches the brake limit at full speed
    # and tends to zero at rest. Never travel beyond the goal in one tick.
    distance = max(abs(error))
    if distance < 1e-14:
        return np.zeros_like(error)
    cap = (1.5 * BRAKE[0] * distance / math.sqrt(SPEED[0])) ** (2 / 3)
    return error * (min(SPEED[0], cap, distance / DT) / distance)


class Guard:
    def __init__(self, *, tcp_limit=PROFILE.tcp_speed,
                 stand_margin=PROFILE.stand_margin, self_margin=PROFILE.self_margin):
        if not 0 < tcp_limit <= PROFILE.tcp_speed or min(stand_margin, self_margin) < 0:
            raise ValueError("Invalid geometric or speed limit")
        self.tcp_limit = tcp_limit
        self.stand_margin = stand_margin
        self.self_margin = self_margin
        s = self.s = StandProbe()
        m, d = s.model, s.data
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        s.query(poses(HOME), 0.01)
        n = len(s.parts)
        if (
            not n
            or not np.array_equal(s.arm, np.arange(n, m.ngeom))
            or not np.array_equal(s.parts, np.arange(n))
        ):
            raise ValueError("Stand geometry must precede robot links")
        if len(LINKS) > 32 or len(s.arm) > 48:
            raise ValueError("Guard buffer size exceeded")

        exempt = {frozenset(p) for p in ARM["ignored_self"]}
        exempt.add(frozenset(RUBBER_PADS))
        self.pairs = pairs = np.array(
            [
                (i, j)
                for i, j in itertools.combinations(s.arm, 2)
                if frozenset(self.names[k][4:] for k in (i, j)) not in exempt
            ],
            np.int32,
        )
        ids = {None: -1}
        frames = []
        for i, (name, parent, t, idx, ratio, axis) in enumerate(LINKS):
            ids[name] = i
            joint = idx if idx is not None else (6 if ratio is not None else -1)
            frames.append(
                np.r_[
                    ids[parent],
                    joint,
                    ratio if ratio is not None else 1.0,
                    t[:3].ravel(),
                    axis,
                ]
            )
        self.tip = ids["tcp"]
        if any(
            ids[parent] != i - 1
            or (i in range(1, 7) and index != i - 1)
            or ratio is not None
            for i, (_, parent, _, index, ratio, _) in enumerate(LINKS[: self.tip + 1])
        ):
            raise ValueError("Unexpected arm chain")
        shapes = []
        for i in s.arm:
            j = ids[s.names[i]]
            pose = mat(m.geom_pos[i], np.roll(m.geom_quat[i], -1))
            a = m.geom_aabb[i]
            length = np.linalg.norm(
                pose[:3, 3] + pose[:3, :3] @ a[:3]
            ) + np.linalg.norm(a[3:])
            radii = np.zeros(7)
            k = j
            while k >= 0:
                _, parent, t, idx, ratio, _ = LINKS[k]
                if idx is not None:
                    radii[idx] += length + 1e-7
                elif ratio is not None:
                    radii[6] += abs(ratio) * (length + 1e-7)
                length += np.linalg.norm(t[:3, 3])
                k = ids[parent]
            shapes.append(np.r_[j, pose[:3].ravel(), radii])
        f = np.ascontiguousarray(frames, np.float64)
        g = np.ascontiguousarray(shapes, np.float64)
        assert f.shape == (len(LINKS), 18) and g.shape == (len(s.arm), 20)
        self.t = lib.initialize(
            m._address,
            d._address,
            n,
            len(pairs),
            pairs.ctypes.data,
            f.ctypes.data,
            len(f),
            g.ctypes.data,
        )
        self.out = np.zeros(7)
        self.ptr = self.out.ctypes.data

    def speed_ok(self, x, u):
        if not self.t:
            raise RuntimeError("guard closed")
        x, u = vector(x), vector(u)
        return bool(
            lib.cartesian(
                self.t,
                x.ctypes.data,
                u.ctypes.data,
                self.tip,
                DT,
                BRAKE[0],
                self.tcp_limit,
            )
        )

    def path(self, x, y):
        if not self.t:
            raise RuntimeError("guard closed")
        x, y = vector(x), vector(y)
        if np.any((x < MIN-1e-10) | (x > MAX+1e-10) | (y < MIN-1e-10) | (y > MAX+1e-10)):
            return "limit"
        lib.evaluate(
            self.t,
            x.ctypes.data,
            y.ctypes.data,
            self.stand_margin,
            self.self_margin,
            0,
            self.ptr,
        )
        if self.out[0] == 0:
            return ""
        if self.out[0] == 4:
            return "resolution"
        a, b = map(int, self.out[3:5])
        return (
            self.names[a][4:]
            + " / "
            + self.names[b].split("__")[0].removeprefix("arm_")
        )

    def inspect(self, x, r=0.10):
        if not self.t:
            raise RuntimeError("guard closed")
        x = vector(x)
        lib.evaluate(self.t, x.ctypes.data, x.ctypes.data, r, r, -1, self.ptr)
        return self.out[5], self.out[6]

    def close(self):
        if self.t:
            lib.release(self.t)
            self.t = None


def jac(data):
    center = data["tcp"][:3, 3]
    axes = np.stack([data[n][:3, :3] @ axis for n, *_, axis in LINKS[1:7]])
    return np.vstack(
        (
            np.cross(
                axes, center - np.stack([data[n][:3, 3] for n, *_ in LINKS[1:7]])
            ).T,
            axes.T,
        )
    )


def unit(v):
    return v / max(1.0, np.linalg.norm(v))


def keyboard_target(x, frames, keys, scale=1.0):
    # Short forecast around the *actual* TCP, no accumulation when blocked.
    numbers = set(keys).intersection("123456")
    if numbers:
        # One joint, exact direction, same speed/acceleration and collision checks.
        out = x.copy()
        if len(numbers) == 1 and set(keys) <= numbers | {"shift"}:
            j = int(next(iter(numbers))) - 1
            out[j] += (-1 if "shift" in keys else 1) * SPEED[j] * scale * 0.20
        return out, False
    J = jac(frames)
    speed = 0.15 if "shift" in keys else 1.0
    diff = lambda a, b: int(a in keys) - int(b in keys)
    linear = unit(
        np.array(
            [
                diff("d", "a"),
                int("w" in keys or "v" in keys) - int("s" in keys),
                diff("r", "f"),
            ],
            float,
        )
    )
    rollpitch = np.array([diff("up", "down"), diff("right", "left"), 0.0])
    spin = frames["tcp"][:3, 2] * diff("e", "q")
    omega = unit(rollpitch + spin) * 0.72
    twist = np.r_[linear * PROFILE.tcp_speed, omega] * (speed * scale)
    v = np.zeros(7)
    if np.any(twist):
        u, d, vt = np.linalg.svd(J, full_matrices=False)
        # Uniform scaling preserves the twist direction at joint limits.
        if d[-1] < 1e-7:
            return x.copy(), True
        direction = vt.T @ ((u.T @ twist) / d)
        v[:6] = direction / max(1.0, max(abs(direction)) / (PROFILE.joint_speed * scale))
        # Match the requested twist at the midpoint of the next short arc.
        mid = x.copy()
        mid[:6] += v[:6] * (DT * 0.5)
        Jmid = jac(poses(mid))
        try:
            direction = np.linalg.solve(Jmid, twist)
        except np.linalg.LinAlgError:
            return x.copy(), True
        v[:6] = direction / max(
            1.0,
            max(abs(direction)) / (PROFILE.joint_speed * scale),
            np.linalg.norm(J[:3] @ direction) / (PROFILE.tcp_speed * scale),
        )
    v[6] = diff("c", "x") * SPEED[6] * speed
    return x + v * 0.20, False


class Controller:
    def __init__(self, *, guard=None, reaction_s=PROFILE.reaction_s):
        if not 0 <= reaction_s or not math.isfinite(reaction_s):
            raise ValueError("Invalid delay")
        self.reaction_s = reaction_s
        self.guard = Guard() if guard is None else guard
        self.reset()

    def reset(self, start=HOME):
        self.x = vector(start).copy()
        self.v = np.zeros(7)
        self.frames = poses(self.x)
        self.why = ""
        self.braked = 0
        self.blocked = False
        reason = self.guard.path(self.x, self.x)
        if reason:
            raise ValueError("Invalid initial position: " + reason)

    def braking_path(self, x, u):
        # The transport may keep the last command active before braking.
        if self.reaction_s and np.any(u[:6]):
            # Only the six servoj axes coast during RTDE expiry. The independent
            # gripper has its own travel stops and is not a seventh UR joint.
            delayed = x.copy()
            delayed[:6] += self.reaction_s * u[:6]
            reason = self.guard.path(x, delayed)
            if reason:
                return reason
            x = delayed
        ta = max(abs(u[:6])) / BRAKE[0]
        tg = abs(u[6]) / BRAKE[6]

        def horizon(t):
            if t <= DT:
                return DT
            n = math.ceil(t / DT)
            return DT * n * (1.0 - 0.5 * (n - 1) * DT / t)

        end = x + u * horizon(ta)
        end[6] = x[6] + u[6] * horizon(tg)
        # Each tick is one straight interval in seven coordinates. When one
        # component has stopped, the entire remainder is one straight segment.
        here = x
        for j in range(1, math.ceil(min(ta, tg) / DT) + 1):
            t = (j - 1) * DT * 0.5
            z = x + u * (j * DT * (1.0 - t / ta))
            z[6] = x[6] + u[6] * (j * DT * (1.0 - t / tg))
            reason = self.guard.path(here, z)
            if reason:
                return reason
            here = z
        return self.guard.path(here, end)

    def check_step(self, x, previous, u):
        """Check the reference and the entire stop, including transport delay."""
        if (np.any(abs(u) > SPEED + 1e-9)
                or np.any(abs(u - previous) > ACC * DT + 1e-9)
                or not self.guard.speed_ok(x, u)):
            return "dynamics"
        return self.guard.path(x, x + u * DT) or self.braking_path(x, u)

    def commit(self, u, reason=""):
        self.why = reason
        self.blocked = bool(reason and reason not in ("limit", "deadline", "cancel"))
        self.braked += int(bool(reason))
        self.x = np.clip(self.x + u * DT, MIN, MAX)
        self.v = u
        if np.any(u):
            self.frames = poses(self.x)

    def brake(self, reason="cancel"):
        self.commit(decelerate(self.v), reason)

    def step(self, target, *, deadline=None, keys=False):
        x, v = self.x, self.v
        err = target - x
        if keys:
            requested = np.clip(err / 0.20, -SPEED, SPEED)
        else:
            requested = np.empty(7)
            requested[:6] = arm_approach(err[:6])
            requested[6:] = approach(err[6:], SPEED[6], ACC[6])
        # One physical closure angle drives all finger links. Interpolate that angle,
        # not raw PRE counts, whose calibration has flat spots at both ends.
        if not np.any(v) and not np.any(requested):
            self.why = ""
            self.blocked = False
            return
        dv = requested - v
        u = v + dv / max(1.0, np.max(abs(dv[:6]) / (ACC[:6] * DT)))
        # Handle a held gripper key independently of the arm acceleration.
        u[6] = v[6] + np.clip(dv[6], -DT * ACC[6], DT * ACC[6])
        # The previous tick already certified the braking velocity. Interpolate
        # inside the acceleration bounds and leave the jaw request independent.
        if not self.guard.speed_ok(x, u):
            low = decelerate(v)
            high = u.copy()
            for _ in range(12):
                mid = 0.5 * (low + high)
                if self.guard.speed_ok(x, mid):
                    low = mid
                else:
                    high = mid
            u[:6] = low[:6]
        # Exact travel to a mechanical jaw stop for a discrete linear ramp.
        # If n ticks are required, travel = n*h*(speed - (n-1)*a*h/2).
        if u[6] != 0:
            rem = abs((MAX[6] if u[6] > 0 else MIN[6]) - x[6])
            n = max(
                1, math.ceil((math.sqrt(1 + 8 * rem / (BRAKE[6] * DT * DT)) - 1) / 2)
            )
            cap = rem / (n * DT) + 0.5 * (n - 1) * BRAKE[6] * DT
            u[6] = np.sign(u[6]) * min(abs(u[6]), cap)
        # One shared geometric test. The arm and motor can stop at different times.
        why = self.check_step(x, v, u)
        if deadline is not None and time.monotonic() >= deadline:
            why = "deadline"
        if why:
            self.brake(why)
        else:
            self.commit(u)

    def keys(self, held, *, pinched=False, deadline=None):
        if "reset" in held:
            self.reset()
            return
        if "space" in held or not held:
            self.brake("")
            return
        target, singular = keyboard_target(
            self.x, self.frames, held, self.guard.tcp_limit / PROFILE.tcp_speed
        )
        if pinched and target[6] > self.x[6]:
            target[6] = self.x[6]
        self.step(target, keys=True, deadline=deadline)
        if singular:
            self.why = "singular"

    def close(self):
        self.guard.close()
