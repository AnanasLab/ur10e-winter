import sys, time
import numpy as np
from sorbonne_control import Realtime
from sorbonne_control.transfer import props
from examples.transfer import policy
from sorbonne import CAMERAS

engine = sys.argv[1] if len(sys.argv) > 1 else "mujoco"
quality = sys.argv[2] if len(sys.argv) > 2 else "off"
with Realtime(
    engine=engine,
    quality=quality,
    views=CAMERAS if len(sys.argv) < 4 else (sys.argv[3],),
) as r:
    seen = []
    r.env.on_frame = lambda t, *_: seen.append(t)
    obs = r.reset(props())
    stamp = r.started
    frames = set()
    for _ in range(80):
        obs = r.step(*policy(obs))
        if obs["image"] is not None:
            frames.add(round(obs["time"] - obs["image_age"], 4))
    end = time.monotonic()
    print(
        "Hz",
        obs["time"] * 125 / (end - stamp),
        "unique",
        len(frames),
        "exposures",
        len(seen),
        "camera Hz",
        sum(t > 0 for t in seen) / (end - stamp),
        "skips",
        r.misses,
        "late checks",
        r.late_checks,
        "p50 p99 max ms",
        np.percentile(np.array(r.env.timing) * 1000, [50, 99, 100], axis=0),
        flush=True,
    )
    r.set_target(obs["q"] + [0.5, 0, 0, 0, 0, 0], 0.088)
    time.sleep(0.16)
    assert max(abs(r.observe()["dq"])) > 0.05
    time.sleep(0.85)
    assert r.expired and max(abs(r.observe()["dq"])) < 1e-8
    print("heartbeat stopped motion", r.expired, flush=True)
