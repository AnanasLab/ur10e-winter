"""Faster development loop. Only expose cameras at rests. Full actuator dynamics.

The normal runner remains the source of end-to-end results. Here the unobserved
frames between looks are skipped. No simulation state is passed to Pilot.
"""

from pathlib import Path
import argparse, sys, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np
from sorbonne_control import Env
from sorbonne_control.gifts import Gifts
from sorbonne_control.environment import due
from sorbonne_control.runner import encode
from sorbonne_control.layout import INV
from pilot import Pilot, dump
from arm import center


def run(e, out, seed, opt):
    path = out / str(seed)
    path.mkdir(exist_ok=True, parents=True)
    if (path / "result.json").exists():
        return
    task = Gifts(seed=seed)
    e.capture_enabled = False
    e.reset(task.props())
    task.attach(e)
    pilot = Pilot(journal=path / "trace.jsonl", threaded=False, moves=opt.moves, limit=opt.limit)
    before = time.monotonic()
    key = None
    idx = None
    views = 0
    blocks = 0
    pose = lambda obj: INV @ e.scene.truth["objects"][obj]["pose"]
    decision = 0
    plan_index = 0
    last_plan = None
    rng = np.random.default_rng(seed + 14000)

    def record(**d):
        with (path / "stages.jsonl").open("a") as f:
            f.write(dump(dict(t=round(e.tick * 0.008, 3), **d)) + "\n")

    def look():
        nonlocal views
        views += 1
        e.capture_enabled = True
        # Camera-only warmup, preserving the normal acquisition and latency queue.
        e.advance(e.lag + 18)
        e.capture_enabled = False
        obs = e.observe()
        for k in opt.skip.split(","):
            obs["images"].pop(k, None)
        if opt.rotate_drop:
            names = tuple(sorted(obs["images"]))
            if len(names) > 2:
                obs["images"].pop(names[(views - 1) % len(names)])
        if opt.light or opt.px:
            from robustness import altered

            obs["images"] = {k: altered(im, rng, opt.px, opt.light) for k, im in obs["images"].items()}
        if opt.images:
            for k, v in obs["images"].items():
                cv.imwrite(str(path / f"{views}-{k}.jpg"), v[:, :, ::-1])
        record(phase="look", truth={k: pose(k)[:3, 3] for k in task.names + [task.mode]})
        return obs

    try:
        while e.tick * 0.008 < opt.limit and not task.terminal:
            fresh = pilot.phase == "look"
            obs = look() if fresh else e.observe()
            if obs["motion_blocked"]:
                blocks += 1
            e.blocked = False
            then = time.monotonic()
            cmd = pilot.tick(obs)
            if fresh:
                # The actuator cannot start until the synchronous search has
                # returned. Charge search latency to the episode, not to the
                # first motion. The real runner already does this asynchronously.
                ticks = round(125 * (time.monotonic() - then))
                e.advance(ticks)
                if pilot.phase == "view":
                    pilot.view_started += ticks * 0.008
                if pilot.phase == "act":
                    pilot.executor.start += ticks * 0.008
                    pilot.executor.last_progress += ticks * 0.008
            if isinstance(cmd, dict):
                break
            a = pilot.executor.stage if pilot.phase == "act" else None
            if a is not None and a is not key:
                p = pilot.executor.plan
                if p is not last_plan:
                    plan_index += 1
                    last_plan = p
                    idx = min(task.names, key=lambda k: np.linalg.norm(pose(k)[:2, 3] - p.obj.xy))
                record(
                    phase=a.phase,
                    move=plan_index,
                    uid=p.obj.uid,
                    key=idx,
                    pose=pose(idx),
                    w=obs["gripper_width"],
                    tip=center(obs["q"], obs["gripper_width"]),
                    blocked=obs["motion_blocked"],
                )
                key = a
            e.set_target(*cmd)
            decision = max(decision + 1, e.tick * 15 // 125 + 1)
            e.advance(due(decision, 15) - e.tick)
        result = task.finish(e, "finished" if pilot.done else "time_limit")
        result.update(
            engine=e.scene.cfg.engine,
            camera="at rest",
            views=views,
            moves=pilot.world.moves,
            noise=dict(light=opt.light, px=opt.px, skip=opt.skip, rotating_dropout=opt.rotate_drop),
            duration=round(result["stop_tick"] * 0.008, 3),
            blocked=blocks,
            wall=round(time.monotonic() - before, 3),
            predicted=len(pilot.world.bases),
            forms={i["name"]: i["form"] for i in task.specs},
            end={k: pose(k) for k in task.names + [task.mode]},
            contacts=e.contact_events,
        )
        (path / "result.json").write_text(encode(result))
        print(
            seed,
            result["mode"],
            result["score"],
            pilot.world.moves,
            result["duration"],
            result["wall"],
            result["status"],
            result["counted"],
            flush=True,
        )
    finally:
        pilot.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--engine", choices=("isaac", "mujoco"), default="mujoco")
    p.add_argument("--limit", type=float, default=420.0)
    p.add_argument("--moves", type=int, default=0)
    p.add_argument("--skip", default="")
    p.add_argument("--rotate-drop", action="store_true")
    p.add_argument("--light", action="store_true")
    p.add_argument("--px", type=float, default=0.0)
    p.add_argument("--images", action="store_true")
    args = p.parse_args()
    with Env(quality="rtx-speed", engine=args.engine) as e:
        for seed in args.seeds:
            run(e, args.out, seed, args)
