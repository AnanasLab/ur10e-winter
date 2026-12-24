"""Offline geometry validation and adverse approaches to floor, sides and grip."""

from sorbonne_control.control import HOME, A, MAX, Controller, poses, tcp
from sorbonne.model import gap
import numpy as np

from sorbonne.proximity import StandProbe

r = np.random.default_rng(42)
c = Controller()
p = StandProbe()


def compare(x):
    d = c.guard.s.data
    dmin, ds = c.guard.inspect(x, r=0.04)
    other = p.query(poses(x), 0.04)
    err = max(
        np.max(abs(d.geom_xpos - p.data.geom_xpos)),
        np.max(abs(d.geom_xmat - p.data.geom_xmat)),
    )
    assert err < 1e-8, (err, x)
    assert abs(dmin - min([0.04] + [h["separation"] for h in other])) < 1e-7, (
        dmin,
        other[:1],
    )


for i in range(220):
    v = HOME.copy()
    v[6] = r.uniform(*[A[0], A[-1]])
    v[:6] += r.normal(0, 0.35, 6)
    compare(v)
print("FK and stand probe cross-check passed 220")


def nudge(names, ticks, release=True):
    mn = 1
    contact = False
    why = ""
    after = []
    for i in range(ticks + (50 if release else 0)):
        old = c.x.copy()
        c.keys(set(names.split()) if i < ticks else set())
        if c.blocked:
            why = c.why
            contact = True
        ds, sl = c.guard.inspect(c.x, 0.02)
        mn = min(mn, ds)
        assert ds >= -1.0e-9 and sl >= 0.005 - 1e-8, (names, i, ds, sl, c.x)
        if i % 10 == 0 or (ds < 0.001 and np.any(old != c.x)):
            compare(c.x)
        if ds < 0.005 and np.any(old != c.x):
            for f in (0.25, 0.5, 0.75):
                x = old * (1.0 - f) + c.x * f
                a, b = c.guard.inspect(x, 0.02)
                assert a >= 0 and b >= 0.005 - 1e-8
        after.append(c.x.copy())
    print(
        names,
        ticks,
        why,
        "min mm",
        round(mn * 1000, 6),
        "opening",
        round(gap(c.frames) * 1e3, 3),
        "tcp",
        np.round(c.frames["tcp"][:3, 3] * 1e3, 2),
    )
    if release:
        assert max(abs(c.v)) < 1e-8, c.v
    return contact


assert nudge("f", 320)
nudge("r", 45)
c.reset()
nudge("x", 175)
assert nudge("f", 365)
t = tcp(c.x)
assert nudge("c", 190)
assert abs(t - tcp(c.x)).max() < 1.0e-9
nudge("x", 140)
for k in ["a", "d", "w", "s"]:
    c.reset()
    nudge("f", 133)
    if k in ["a", "d"]:
        nudge(k, 270)
        nudge("x", 220)
    else:
        nudge(k, 215)
c.reset()
assert nudge("x f", 360)
nudge("r", 100)
c.reset()
for k in ["up", "right", "e", "q", "left", "down"]:
    nudge(k, 60)
print("DONE")
# Move down with open jaws, ending about 15 mm above the floor.
c = Controller()
c.keys({"x"})
for _ in range(165):
    c.keys({"x"})
for _ in range(235):
    c.keys({"f"})
    if c.guard.inspect(c.x)[0] < 0.07:
        break
for _ in range(50):
    c.keys(set())
if c.guard.inspect(c.x)[0] < 0.017:
    for _ in range(110):
        c.keys({"r", "shift"})
        if c.guard.inspect(c.x)[0] > 0.018:
            break
    for _ in range(50):
        c.keys(set())
for _ in range(260):
    if c.guard.inspect(c.x)[0] < 0.016:
        break
    c.keys({"f", "shift"})
for _ in range(50):
    c.keys(set())
start_gap = c.guard.inspect(c.x)[0]
unsafe = c.x.copy()
unsafe[6] = MAX[6]
unsafe_distance = c.guard.inspect(unsafe)[0]
start = c.x.copy()
qpos = gap(c.frames)
print(
    "closing: gap at start and if fully closed (mm)",
    start_gap * 1000,
    unsafe_distance * 1000,
)
assert start_gap > 0.001 and unsafe_distance < 0
assert nudge("c", 200)
assert np.allclose(c.x[:6], start[:6]) and 0.001 < gap(c.frames) < qpos - 0.001
nudge("x", 180)
assert gap(c.frames) > 0.14
print("MID-CLOSURE AND WITHDRAWAL PASSED")
