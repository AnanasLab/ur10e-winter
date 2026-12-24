"""Offline continuous re-compilation of stored RGB observations for the stand.

No activation and no controller connections. Search timings include the native
clearance checker. Motion durations refer to the generated joint stream only.
"""

from scenes import load
from pathlib import Path
from plan import Planner, HOME
from world import World
from stand.actor import Actor
from stand.schedule import statistics
from pilot import dump
import time, argparse, multiprocessing, socket
import numpy as np


def offline(*a, **k):
    raise RuntimeError("network disabled for offline trajectory check")


def init():
    socket.create_connection = offline
    global solver, actor
    solver = Planner()
    solver.arm.guard.stand_margin = 0.003
    actor = Actor(solver.arm, lambda *a, **k: None)


def episode(job):
    path, seed = job
    w = World()
    w.update(load(path / f"{seed}.json"))
    rng = np.random.default_rng(seed + 38)
    q = HOME + rng.normal(0, 0.00026, 6)
    g = dict(POS=int(rng.integers(8, 221)))
    log = []
    elapsed = 0.0
    t0 = time.monotonic()
    failures = []
    for _ in range(18):
        if not w.targets:
            break
        width = actor.width(g["POS"])
        plan = solver.choose(w, q, min(0.14, width), budget=5.0)
        if not plan:
            break
        others = [o for o in w.objects if o.uid != plan.obj.uid]
        prepared, why = actor.prepare(plan, q, g, w.goal, others)
        if not prepared:
            failures.append(dict(plan=plan.summary(), why=why))
            if why.startswith(("close:", "fetch:")):
                w.failed_grips.setdefault(plan.obj.uid, []).append(plan.grip)
            else:
                w.failed_routes.setdefault(plan.obj.uid, []).append((plan.grip.yaw, plan.drop.xy))
            continue
        blocks, opened, closed = prepared
        b = [statistics(s) for s in blocks]
        generated = [actor.api.flow.script(step) for step in blocks]
        sec = sum(r["seconds"] for r in b)
        log.append(
            dict(
                plan=plan.summary(),
                seconds=sec,
                blocks=b,
                prev=g["POS"],
                opened=opened,
                closed=closed,
                lengths=list(map(len, generated)),
            )
        )
        elapsed += sec
        w.predict(plan)
        q = blocks[-1]["q"][-1] + rng.normal(0, 0.00026, 6)
        g = dict(POS=opened)
    return dict(
        seed=seed,
        mode=w.goal.mode,
        planned=len(w.bases),
        moves=log,
        issues=failures,
        remaining=[o.uid for o in w.active],
        programmed=elapsed,
        wall=time.monotonic() - t0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", default=31000, type=int)
    p.add_argument("--count", default=32, type=int)
    p.add_argument("--jobs", default=3, type=int)
    a = p.parse_args()
    jobs = [(a.path, s) for s in range(a.start, a.start + a.count)]
    with (
        multiprocessing.get_context("spawn").Pool(a.jobs, initializer=init) as pool,
        a.out.open("w") as f,
    ):
        for r in pool.imap_unordered(episode, jobs):
            f.write(dump(r) + "\n")
            f.flush()
            print(
                r["seed"],
                r["mode"],
                r["planned"],
                round(r["programmed"], 1),
                len(r["issues"]),
                round(r["wall"], 1),
                flush=True,
            )
