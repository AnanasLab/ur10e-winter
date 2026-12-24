"""Isolate a selected pickup, keeping all other objects in the scene.

The evaluator selects an object by identity. The planner only gets the cached RGB
measurements for the layout. No other truth data is used before execution.
"""

import sys, time, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenes import load
from world import World
from plan import Planner, HOME
from pilot import Executor, dump
from sorbonne_control import Env
from sorbonne_control.layout import INV
from sorbonne_control.gifts import Gifts
from sorbonne_control.environment import due
import numpy as np


class Selection(World):
    focus = None

    @property
    def active(self):
        return [a for a in super().active if self.focus is None or a.uid == self.focus]

    @property
    def targets(self):
        return self.active


def batch(job):
    seed, root, forms, engine, stand, follow, min_height = job
    obs = load(root / f"{seed}.json")
    if not obs.goal:
        return []
    w = Selection()
    w.update(obs)
    task = Gifts(seed=seed)
    out = []
    for spec in task.props()[:-1]:
        if spec["form"] not in forms:
            continue
        ident = spec["name"]
        xy = (INV @ spec["pose"])[:2, 3]
        t = min(w.objects, key=lambda o: np.linalg.norm(o.xy - xy))
        if t.height < min_height:
            continue
        w.focus = t.uid
        start = time.monotonic()
        plan = solver.choose(w, HOME, 0.0, budget=3.0)
        r = dict(
            seed=seed,
            mode=task.mode,
            form=spec["form"],
            key=ident,
            search=time.monotonic() - start,
            plan=None,
        )
        out.append(r)
        if not plan:
            r.update(why=solver.reasons.most_common(3))
            continue
        e = env
        e.reset(task.props())
        task.attach(e)
        e.advance(40)
        if stand:
            from stand_twin import Twin, Actor
            from types import SimpleNamespace

            trial = Twin(e, task, SimpleNamespace(follow=follow))
            records = []
            actor = Actor(
                solver.arm,
                lambda event, **kw: records.append(dict(event=event, **kw)),
                devices=trial.api,
            )
            q, g = actor.start()
            others = [o for o in w.objects if o.uid != plan.obj.uid]
            run, why = actor.prepare(plan, q, g, w.goal, others)
            released = False
            if run:
                try:
                    released, _, _ = actor.execute(plan, q, g, w.goal, run, others)
                except (ValueError, RuntimeError) as ex:
                    why = repr(ex)
            result = task.finish(e)
            pose = INV @ e.scene.truth["objects"][ident]["pose"]
            r.update(
                plan=plan.summary(),
                status=result["status"],
                ok=ident in result["counted"],
                release=released,
                error=float(np.linalg.norm(pose[:2, 3] - plan.expected)),
                events=records,
                why=why,
                loss=trial.dropped,
                tilt=result["max_tree_tilt_deg"],
            )
            continue
        x = Executor()
        x.load(plan, 0.0)
        log = []
        x.log = lambda name, **kw: log.append(dict(event=name, **kw)) if name != "phase" else None
        held_error = []
        first_lift = None
        stage = None
        for step in range(580):
            o = e.observe()
            e.blocked = False
            cmd = x.advance(o)
            if cmd is None:
                break
            if x.stage != None and x.stage is not stage:
                stage = x.stage
                p = INV @ e.scene.truth["objects"][ident]["pose"]
                if first_lift is None and stage.phase == "lift":
                    first_lift = float(np.linalg.norm(p[:2, 3] - xy))
                held_error.append(
                    [
                        stage.phase,
                        round(o["gripper_width"] * 1000, 2),
                        round(p[2, 3] * 1000, 1),
                        round(p[2, 2], 3),
                    ]
                )
            e.set_target(*cmd)
            e.advance(due(step + 1, 15) - due(step, 15))
            if task.terminal:
                break
        result = task.finish(e)
        pose = INV @ e.scene.truth["objects"][ident]["pose"]
        err = np.linalg.norm(pose[:2, 3] - plan.expected)
        r.update(
            plan=plan.summary(),
            status=result["status"],
            ok=ident in result["counted"],
            release=x.success,
            error=err,
            yaw=float(np.arctan2(pose[1, 0], pose[0, 0])),
            events=log,
            stages=held_error,
            offset=first_lift,
            tilt=result["max_tree_tilt_deg"],
        )
    return out


def init(engine):
    global env, solver
    env = Env(quality="off", engine=engine)
    solver = Planner()


if __name__ == "__main__":
    import multiprocessing

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=31000)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--forms", default="star,fir,heart,hex,oval")
    p.add_argument("--min-height", type=float, default=0.0)
    p.add_argument("--stand", action="store_true")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--engine", default="mujoco")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    jobs = [
        (i, a.root, a.forms.split(","), a.engine, a.stand, a.follow, a.min_height)
        for i in range(a.start, a.start + a.count)
    ]
    with (
        multiprocessing.get_context("spawn").Pool(
            a.jobs, initargs=(a.engine,), initializer=init
        ) as pool,
        a.out.open("w") as f,
    ):
        for rows in pool.imap_unordered(batch, jobs):
            for r in rows:
                f.write(dump(r) + "\n")
                f.flush()
                print(
                    r["seed"],
                    r["mode"],
                    r["form"],
                    r.get("ok"),
                    round(r.get("error", -0.001) * 1000),
                    flush=True,
                )
