"""Isolate accumulated physics error with one initial RGB observation per roll-out.

No post-move images. For development only. Use replay.py or the standard runner
for results with fresh observations after each move.
"""

from pick_bench import Env, Planner, Executor, World, Gifts, INV, due, load, dump
from pathlib import Path
import argparse, time, multiprocessing, numpy as np


def init(engine):
    global env, solver
    env = Env(quality="off", engine=engine)
    solver = Planner()


def run(job):
    seed, root, budget = job
    obs = load(root / f"{seed}.json")
    world = World()
    world.update(obs)
    task = Gifts(seed=seed)
    env.reset(task.props())
    task.attach(env)
    env.advance(40)
    t0 = time.monotonic()
    actual = lambda ident: INV @ env.scene.truth["objects"][ident]["pose"]
    log = []
    events = []
    skip = []
    dc = 0
    for k in range(len(world.objects)):
        o = env.observe()
        st = time.monotonic()
        p = solver.choose(world, o["q"], o["gripper_width"], budget=budget)
        used = time.monotonic() - st
        skip = solver.reasons.most_common(4)
        if p is None:
            break
        x = Executor()
        x.load(p, o["time"])
        ident = min(task.names, key=lambda key: np.linalg.norm(actual(key)[:2, 3] - p.obj.xy))
        r = dict(ident=ident, src=actual(ident), plan=p.summary(), search=used)
        x.log = lambda k, **kw: events.append(dict(event=k, **kw)) if k != "phase" else None
        for step in range(580):
            o = env.observe()
            env.blocked = False
            cmd = x.advance(o)
            if cmd is None:
                break
            env.set_target(*cmd)
            env.advance(due(dc + 1, 15) - due(dc, 15))
            dc += 1
            if task.terminal:
                break
        delta = actual(ident)[:2, 3] - p.expected
        r.update(
            error=float(np.linalg.norm(delta)),
            end=actual(ident),
            placed=x.success,
            issue=x.error,
            tilt=float(np.degrees(task.max_tilt)),
        )
        log.append(r)
        if task.terminal:
            break
        world.predict(p, x.success)
    final = task.finish(env)
    final.update(
        moves=log,
        events=events,
        wall=time.monotonic() - t0,
        skip=skip,
        forms={s["name"]: s["form"] for s in task.specs},
        contacts=env.contact_events,
        end={i: actual(i) for i in task.names},
    )
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--engine", default="mujoco")
    p.add_argument("--jobs", default=4, type=int)
    p.add_argument("--budget", default=5.0, type=float)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, a.root, a.budget) for s in a.seeds]
    with multiprocessing.get_context("spawn").Pool(
        a.jobs, initargs=(a.engine,), initializer=init
    ) as pool:
        for r in pool.imap_unordered(run, jobs):
            (a.out / f"{r['seed']}.json").write_text(dump(r))
            print(
                r["seed"],
                r["mode"],
                r["score"],
                len(r["moves"]),
                r["status"],
                round(r["wall"], 1),
                [round(1000 * s["error"]) for s in r["moves"]],
                flush=True,
            )
