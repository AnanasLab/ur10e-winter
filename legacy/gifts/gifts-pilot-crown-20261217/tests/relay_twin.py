"""Simulation diagnostic with archived camera estimates and blind second pickup."""

import sys, time, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from stand_twin import Twin, Actor
from sorbonne_control import Env, gifts
from sorbonne_control.layout import generate, pose
from sorbonne_control.gifts import Gifts
from world import World
from plan import Planner
from geometry import rect
from perception import Gift, Goal
from relay import pedestal
from slide import slide, bring_to_edge


def scene(edge=False):
    d = json.loads(
        Path(__file__).with_name("edge_scene.json" if edge else "relay_scene.json").read_text()
    )

    def unpack(cls, v):
        return cls(
            **{
                k: np.array(a) if k in ("xy", "poly", "rim", "profile", "size") else a
                for k, a in v.items()
            }
        )

    world = World()
    world.goal = unpack(Goal, d["goal"])
    for o in d["objects"]:
        world.add(unpack(Gift, o))
    return world, np.array(d["q"]), d["w"]


def box(pt, L, W, H, k):
    dims = np.array([L, W])
    return Gift(np.array(pt), rect(pt, dims, np.pi / 4), H, np.pi / 4, dims, "box", 1.0, 3, k)


def pair(world, idx):
    # A second, controlled test isolates contact from recognition error.
    world.objects = [
        box([-0.27, 0.12], 0.088, 0.088, 0.066, 0),
        box([-0.45, 0.12], 0.089, 0.06, 0.05, 1),
    ]
    density = (160, 100, 220, 160, 220, 100)[idx]
    mu = (0.68, 0.52, 0.83, 0.65, 0.56, 0.8)[idx]
    dx, dy, deg = [(0, 0, 0), (2, -1, 2), (-2, 1, -2), (3, 2, -3), (-3, -2, 3), (1, 2, 4)][idx]
    specs = []
    for o in world.objects:
        size = [*o.size, o.height]
        xy = o.xy + o.uid * np.array([dx, dy]) * 0.001
        specs.append(
            dict(
                name="gift" + str(o.uid + 1),
                kind="festive",
                form="box",
                size=size,
                pose=pose(*xy, o.height / 2 + 0.00015, o.yaw + o.uid * np.deg2rad(deg)),
                mass=density * np.prod(size),
                density=density,
                friction=mu,
                pattern=1,
                ribbon=1,
            )
        )
    return specs + [generate(seed=34003)[-1]]


def trial(planner, e, case):
    world, q, width = scene(case == "edge")
    seed = 34001 if case == "edge" else 34003
    specs = generate(seed=seed) if case in ("slide", "stock", "edge") else pair(world, int(case))
    find = {"slide": slide, "edge": bring_to_edge}.get(case, pedestal)
    plan = find(planner, world, q, width, time.monotonic() + 7.0)
    with patch.object(gifts, "generate", return_value=specs):
        task = Gifts(seed=seed)
    e.capture_enabled = False
    e.reset(task.props())
    task.attach(e)
    ad = Twin(e, task, SimpleNamespace(follow=True))
    actor = Actor(planner.arm, lambda *args, **kwargs: None, 0.22, devices=ad.api)
    q, g = actor.start()
    result = dict(case=case, actions=[])
    before = ad.measured_objects()
    for i in range(2):
        if i:
            plan = planner.choose(world, q, actor.width(g["POS"]), budget=4.0)
        if not plan:
            result["issue"] = "no plan"
            break
        others = [b for b in world.objects if b.uid != plan.obj.uid]
        prepared, why = actor.prepare(plan, q, g, world.goal, others)
        if not prepared:
            result["issue"] = why
            break
        ok, q, g = actor.execute(plan, q, g, world.goal, prepared, others)
        ad.pause(0.45)
        world.predict(plan, ok)
        result["actions"].append(
            dict(
                method=plan.method,
                tilt=plan.side_pitch,
                release=plan.end_pitch,
                ok=bool(ok),
                uid=plan.obj.uid,
                expected=plan.expected.tolist(),
            )
        )
        if not ok or not plan.follow:
            break
    final = task.finish(e)
    after = ad.measured_objects()
    result.update(
        score=final["score"],
        counted=final["counted"],
        time=final["stop_tick"] * 0.008,
        tree_fell=final["tree_fell_s"],
        delta_mm={k: np.round((after[k] - a)[:3, 3] * 1000, 3).tolist() for k, a in before.items()},
    )
    return result


if __name__ == "__main__":
    p = Planner()
    p.arm.guard.stand_margin = 0.003
    try:
        with Env(engine="mujoco", quality="off") as e:
            for case in sys.argv[1:] or ["stock", "slide", "edge", "0", "1", "2", "3", "4", "5"]:
                print(json.dumps(trial(p, e, case)), flush=True)
    finally:
        p.close()
