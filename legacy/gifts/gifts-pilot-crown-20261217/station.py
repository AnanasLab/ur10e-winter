#!/usr/bin/env python3
"""GiftsPilot console for the calibrated stand. Only 'play' can run programmes."""

import argparse, json, signal, sys, time, os
from pathlib import Path
import numpy as np
import cv2 as cv
from arm import HOME
from geometry import rig
from pilot import dump, Pilot
from world import World
from perception import Vision
from plan import Planner
from look import viewpoint
from stand.sensors import Rig, station_lock, snapshot, valid_joints
from stand.schedule import statistics
from stand.edges import still
from stand.actor import Actor, NeedsView, dependencies

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "frames"
now = time.monotonic

from stand import console
from stand.console import say


def folder_observation(path):
    meta = json.loads((path / "frame.json").read_text())
    q = np.array(meta["q"]) if valid_joints(meta.get("q")) else None
    qs = {k: np.array(qk) for k, qk in meta.get("q_image", {}).items() if valid_joints(qk)}
    images = {}
    for k in rig(HOME):
        files = [path / (k + suffix) for suffix in (".png", ".jpg")]
        hit = next((p for p in files if p.exists()), None)
        if hit is not None:
            im = cv.imread(str(hit))
            if im is None:
                continue
            # Without measured joints only the two fixed cameras have a known pose.
            if k in ("wrist", "shoulder_down") and k not in qs and q is None:
                continue
            images[k] = im[:, :, ::-1].copy()
    return images, HOME.copy() if q is None else q, qs


def summary(obs):
    g = obs.goal
    return dict(
        views=obs.names,
        seconds=round(obs.sec, 3),
        goal=None
        if not g
        else dict(
            mode=g.mode,
            xy=g.xy,
            canopy=g.canopy if g.mode == "tree" else None,
            silhouette_views=g.views,
            clearance=g.clearance if g.mode == "tree" else None,
        ),
        objects=[
            dict(
                xy=o.xy,
                z=o.height,
                dimensions=o.size,
                orientation=o.yaw,
                form=o.kind,
                views=o.views,
                edge_views=o.edge_views,
                quality=o.confidence,
            )
            for o in obs.gifts
        ],
    )


def obstacles(world, plan):
    return [o for o in world.objects if o.uid != plan.obj.uid]


def calibration(api, blocks):
    """Compare fitted geometry and the deployed driver, including the TCP offset."""
    from arm import fast
    from sorbonne.model import fk, last, gap
    from basketball_policy import model

    tcp = model.pose(np.asarray(api.home["offset"]))
    qs = np.vstack(
        [b["q"][::16] for b in blocks] + [b["q"][[j for j, s in b["stops"]]] for b in blocks]
    )
    errors = np.stack([model.error(fast(q)[0], api.driver.fk(q)[0] @ tcp) for q in qs])
    gaps = np.array([gap(last(fk(HOME, float(i)))) for i in range(len(api.gaps))])
    return dict(
        samples=len(qs),
        position_mm=1000 * np.linalg.norm(errors[:, :3], axis=1).max(),
        angle_mrad=1000 * np.linalg.norm(errors[:, 3:], axis=1).max(),
        aperture_mm=1000 * abs(gaps - api.gaps).max(),
    )


def check(actor=True):
    """Compile two complete programmes offline. A check never opens a socket."""
    v = Vision()
    planner = Planner()
    planner.slide_boxes_only = True
    planner.allow_relay = False
    planner.arm.guard.stand_margin = 0.003
    try:
        if actor:
            api = dependencies()
            a = Actor(planner.arm, say, devices=api)
            r = {k: np.array(v) if isinstance(v, list) else v for k, v in api.home.items()}
            api.driver.verify(r, HOME, np.array(api.home["offset"]))
            say("driver", path=str(Path(api.driver.__file__).resolve()), registers=len(api.gaps))
        for mode in ("ring", "tree"):
            ims, q, qs = folder_observation(FIXTURES / mode)
            o = still(v, ims, q, qs)
            w = World()
            w.update(o)
            if len(ims) != 4 or w.goal is None or w.goal.mode != mode or len(w.objects) < 6:
                raise RuntimeError(f"Ошибка проверки RGB. {mode}, {len(w.objects)}")
            p = planner.choose(w, q, 0.085)
            if p is None:
                raise RuntimeError(str(planner.reasons))
            if actor:
                run, why = a.prepare(p, q, dict(POS=a.register(0.085)), w.goal, obstacles(w, p))
                if not run:
                    raise RuntimeError(why)
                blocks, opened, closed = run
                programmes = [api.flow.script(b) for b in blocks]
                if p.method != "slide":
                    prelude, guarded = api.flow.monitored(blocks[1], opened, closed)
                    programmes[1] = prelude + guarded
                offsets = calibration(api, blocks)
                say("calibration", mode=mode, **offsets)
                say(
                    "compiled",
                    mode=mode,
                    blocks=[statistics(b) for b in blocks],
                    open_register=opened,
                    close_register=closed,
                    total_bytes=sum(len(x) for x in programmes),
                )
            say("checked", mode=mode, cameras=list(ims), detected=len(o.gifts), plan=p.summary())
        say("checked_all")
    finally:
        planner.close()


class Session:
    def __init__(self, path):
        self.path = path
        self.t0 = now()
        path.mkdir(parents=True, exist_ok=False)

    def log(self, event, **data):
        r = dict(event=event, s=round(now() - self.t0, 4), **data)
        row = dump(r)
        with (self.path / "journal.jsonl").open("a") as f:
            f.write(row + "\n")
        if event not in ("telemetry", "motor", "load", "fingers", "close_command"):
            say(event, **data)

    def frames(self, images, times, q, number):
        path = self.path / f"view-{number:03d}"
        path.mkdir()
        for k, v in images.items():
            cv.imwrite(str(path / (k + ".jpg")), v[:, :, ::-1], [cv.IMWRITE_JPEG_QUALITY, 96])
        (path / "frame.json").write_text(dump(dict(q=q, times=times)))


def fresh(cameras, since, timeout=1.5):
    until = now() + timeout
    best = ({}, {})
    # Wait for new exposures, including the slowest available feed, after motion.
    while now() < until:
        candidate = cameras.bundle(after=since)
        if len(candidate[0]) >= len(best[0]):
            best = candidate
        if len(best[0]) >= max(2, len(cameras.rings)):
            break
        if len(best[0]) >= 2 and now() - since > 0.32:
            break
        time.sleep(0.016)
    return best


def at_rest(cameras, clock, exposure):
    """Complete a partial RGB burst while the arm is stationary.

    Only combine post-motion samples from this call. A missing stream gets
    one more opportunity to contribute. Never wait for a disconnected device.
    """
    images, times = exposure(cameras, clock())
    if not 2 <= len(images) < len(cameras.rings) or times.keys() != images.keys():
        return images, times
    extra, later = exposure(cameras, clock())
    if not extra or later.keys() != extra.keys():
        return images, times
    # Prefer the more complete group, then the latest one, for shared cameras.
    if len(extra) >= len(images):
        images, extra = extra, images
        times, later = later, times
    add = {k: t for k, t in later.items() if k not in images}
    stamps = [*times.values(), *add.values()]
    if not add or max(stamps) - min(stamps) > 0.45:
        return images, times
    return {**extra, **images}, {**later, **times}


def needs_angle(obj, names, checked, *, eccentric=False):
    """Resolve a weak two-view fit with the wrist before committing to a grasp."""
    return (
        obj.uid not in checked
        and obj.views <= 2
        and (obj.confidence < 0.38 or eccentric)
        and len(names) < 4
        and ("wrist" in names or "shoulder_down" in names)
    )


def session(
    args, job, pilot, actor, cameras, *, clock=now, exposure=fresh, pause=time.sleep, pregrasp=False
):
    """One clock and one decision loop for the stand and its offline commissioning test."""
    from crown import Survey
    survey = Survey()
    world = pilot.world
    from nudge import after_release
    pilot.planner.allow_slide = not getattr(args, "no_push", False)
    pilot.planner.allow_relay = getattr(cameras, "simulation", False)
    pilot.planner.slide_boxes_only = True
    job.log("cameras", available=list(cameras.rings), errors=cameras.errors)
    if len(cameras.rings) < 2:
        job.log("not_ready", issue="Для первой локализации нужны два ракурса")
        return 2
    deadline = clock() + args.seconds
    q, g = actor.start(activate=getattr(args, "activate", False))
    tries = 0
    views = 0
    inspected = set()
    rejected = 0
    reserve = 7.0
    looking = False
    while clock() < deadline and (not args.moves or world.moves < args.moves):
        q = actor.position()
        ims, ts = at_rest(cameras, clock, exposure)
        if len(ims) < 2:
            job.log("waiting_for_frames", available=list(ims))
            continue
        views += 1
        job.frames(ims, ts, q, views)
        seen = still(pilot.vision, ims, q)
        measurement = summary(seen)
        world.update(seen)
        if world.slide_result:
            job.log("slide_result", **world.slide_result)
        survey.finish(world, seen, job.log)
        if survey.origin is not None:
            back = survey.depart(pilot.planner.arm, world, q, actor.width(g["POS"]))
            if back is not None:
                q = actor.go_back(q, g, [back], world.goal, world.objects)
                looking = False
        job.log(
            "view",
            n=len(seen.gifts),
            mode=world.goal.mode if world.goal else None,
            cameras=seen.names,
            placed=len(world.bases),
            unseen=list(world.hidden),
            seconds=seen.sec,
            measurement=measurement,
            centre=world.goal.xy if world.goal else None,
            tracks=[
                dict(
                    uid=o.uid,
                    xy=o.xy,
                    size=o.size,
                    height=o.height,
                    z=o.support,
                    yaw=o.yaw,
                    kind=o.kind,
                    views=o.views,
                )
                for o in world.objects
            ],
        )
        if world.improve_view:
            job.log("combine_views")
            continue
        if seen.goal and world.provisional is not None:
            job.log("repeat_goal", shift=np.linalg.norm(world.goal.xy - world.provisional))
            continue
        nudge = None
        if len(seen.names) >= 2 and world.pending_nudge is not None:
            nudge = after_release(pilot.planner, world, seen, ims, q, actor.width(g["POS"]), job.log)
        if len(seen.names) >= 2 and world.packed and nudge is None:
            break
        if len(seen.names) < 2 or not world.goal or not world.objects or not seen.gifts:
            pause(0.3)
            continue
        width = min(0.14, actor.width(g["POS"]))
        if deadline - clock() <= reserve:
            break
        view = survey.start(pilot.planner, world, q, width, seen, job.log)
        if view is not None:
            q = actor.go_back(q, g, [view], world.goal, world.objects)
            looking = True
            continue
        pilot.planner.round = tries
        plan = nudge or (
            pilot.planner.choose(
                world,
                q,
                width,
                budget=min(14.0, 5.0 + 3 * tries, max(0.01, deadline - clock() - reserve)),
                explore=tries > 0,
            )
            if world.targets
            else None
        )
        if plan is None:
            tries += 1
            job.log(
                "reobserve",
                cause=pilot.planner.reasons.most_common(5),
                tested=getattr(world.goal, "tests3d", 0),
                cleared=getattr(world.goal, "cleared", 0),
                strategy=tries - 1,
            )
            if tries >= 3 and world.goal.mode != "tree":
                break
            if deadline - clock() > 12.0:
                view = viewpoint(pilot.planner, world, q, width, tries - 1)
                if view:
                    job.log(
                        "viewpoint",
                        q=view.q,
                        focus=getattr(world.goal, "look_at", None),
                        wrist_views=len(getattr(world.goal, "wrists", [])),
                        search=tries,
                    )
                    q = actor.go_back(q, g, [view], world.goal, world.objects)
                    looking = True
            continue
        # Reuse the ordinary observation motion and collision checks. If
        # another angle is unavailable the current plan remains a candidate.
        # A contact in the outer half of the footprint is sensitive to
        # torque from a small centre error, even for a confident contour.
        eccentric = np.linalg.norm(plan.grip.offset) > 0.25 * min(plan.obj.size)
        if (
            plan.method != "slide"
            and needs_angle(plan.obj, seen.names, inspected, eccentric=eccentric)
            and deadline - clock() > 12.0
        ):
            inspected.add(plan.obj.uid)
            view = viewpoint(pilot.planner, world, q, width)
            if view:
                job.log("viewpoint", q=view.q, uid=plan.obj.uid, confidence=plan.obj.confidence)
                q = actor.go_back(q, g, [view], world.goal, world.objects)
                looking = True
                continue
        others = obstacles(world, plan)
        run, why = actor.prepare(plan, q, g, world.goal, others)
        if not run:
            job.log("alternative", reason=why)
            if plan.method == "slide":
                if not nudge:
                    world.slides[plan.obj.uid] += 1
                continue
            if why.startswith(("close:", "fetch:")):
                world.failed_grips.setdefault(plan.obj.uid, []).append(plan.grip)
            else:
                world.failed_routes.setdefault(plan.obj.uid, []).append(
                    (plan.grip.yaw, plan.drop.xy)
                )
            continue
        estimated = sum(b["seconds"] for b in run[0])
        if plan.follow and clock() + estimated + reserve + 30.0 > deadline:
            pilot.planner.allow_relay = False
            job.log("skip_staging", remaining=deadline - clock(), motion=estimated)
            continue
        if clock() + estimated + reserve > deadline:
            job.log("budget", remaining=deadline - clock(), motion=estimated)
            if nudge:
                continue
            if plan.method == "slide":
                world.slides[plan.obj.uid] = 2
                continue
            break
        started = clock()
        back = None
        try:
            if pregrasp and plan.method != "slide":
                from stand.wrist import inspect

                initial = plan
                job.log("pregrasp", move=world.moves + 1, **initial.summary())
                plan, run, q, g, back = inspect(
                    job, views, pilot, actor, cameras, initial, run, q, g, deadline, clock
                )
                if plan is None:
                    world.failures[initial.obj.uid] += 1
                    world.failed_grips.setdefault(initial.obj.uid, []).append(initial.grip)
                    rejected += 1
                    if rejected >= 3 and world.goal.mode != "tree":
                        break
                    tries += 1
                    continue
                rejected = 0
                others = obstacles(world, plan)
                estimated = sum(b["seconds"] for b in run[0])
                started = clock()
            job.log("plan", move=world.moves + 1, seconds=estimated, **plan.summary())
            if pregrasp and plan.method != "slide":
                ok, q, g = actor.execute(plan, q, g, world.goal, run, others, verify_open=True)
            else:
                ok, q, g = actor.execute(plan, q, g, world.goal, run, others)
            if not ok and back and np.max(abs(q - run[0][0]["q"][0])) < 0.0035:
                q = actor.go_back(q, g, back, world.goal, world.objects)
        except NeedsView:
            q, g = actor.start()
            continue
        if ok:
            reserve = max(reserve, clock() - started - estimated + 1.0)
        world.predict(plan, ok)
        if ok:
            looking = False
        job.log(
            ("slid" if plan.method == "slide" else "released") if ok else "miss", move=world.moves
        )
        tries = 0
    if looking and deadline - clock() > 3.0:
        q = actor.position()
        back = viewpoint(pilot.planner, world, q, actor.width(g["POS"]), home=True)
        if back:
            q = actor.go_back(q, g, [back], world.goal, world.objects)
    if world.moves:
        q = actor.position()
        ims, ts = at_rest(cameras, clock, exposure)
        if len(ims) >= 2:
            job.frames(ims, ts, q, views + 1)
            world.update(still(pilot.vision, ims, q))
            if world.slide_result:
                job.log("slide_result", **world.slide_result)
    job.log("end", moves=world.moves, estimated=len(world.bases), hidden=list(world.hidden))


def play(args):
    """Run a bounded foreground session on the stand with a shared station lock."""

    def cancel(sig, frame):
        raise KeyboardInterrupt()

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    from stand.video import Recording

    job = Session(args.out)
    say("directory", path=str(job.path))
    pilot = Pilot(threaded=False, limit=args.seconds)
    pilot.planner.arm.guard.stand_margin = 0.003
    actor = Actor(pilot.planner.arm, job.log, args.speed / 100)
    try:
        with station_lock(), Rig() as cameras, Recording(job, cameras):
            return session(args, job, pilot, actor, cameras, pregrasp=True)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        job.log("fault", issue=type(exc).__name__ + " " + str(exc))
        raise
    finally:
        pilot.close()


def preview(obs, q, measured, tcps, push=True):
    """Compile the first motion without a jaw transaction or any actuator I/O."""
    world = World()
    world.update(obs)
    if not world.goal or not world.objects:
        say("preview", ready=False, reason="В кадре нужны зона назначения и хотя бы один подарок")
        return
    planner = Planner()
    planner.allow_slide, planner.allow_relay = push, False
    planner.slide_boxes_only = True
    planner.arm.guard.stand_margin = 0.003
    try:
        actor = Actor(planner.arm, say, tcps)
        pos = actor.register(0.085)
        for attempt in range(3):
            plan = planner.choose(world, q, actor.width(pos), budget=6.0, explore=attempt > 0)
            if plan is None:
                continue
            blocks, why = actor.prepare(plan, q, dict(POS=pos), world.goal, obstacles(world, plan))
            if blocks:
                say(
                    "preview",
                    pose="из наблюдения" if measured else "HOME (предположение)",
                    assumed_width=actor.width(pos),
                    programmed_seconds=sum(b["seconds"] for b in blocks[0]),
                    motion_sent=False,
                    **plan.summary(),
                )
                return plan, blocks[0]
            planner.reasons[why] += 1
            world.failed_routes.setdefault(plan.obj.uid, []).append((plan.grip.yaw, plan.drop.xy))
        say("preview", ready=False, issues=planner.reasons.most_common(5))
    finally:
        planner.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices=["check", "offline", "cameras", "observe", "inspect", "preview", "play"],
        default="check",
        nargs="?",
    )
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--speed", type=float, default=22, help="Скорость TCP в см/с")
    p.add_argument(
        "--moves", type=int, default=1, help="Число действий, включая подталкивания, 0 означает всю сессию"
    )
    p.add_argument("--seconds", type=float, default=420.0)
    p.add_argument(
        "--activate",
        action="store_true",
        help="Для play. Активировать выключенный захват. Пальцы могут двигаться.",
    )
    p.add_argument("--json", action="store_true", help="Вывод JSONL")
    p.add_argument(
        "--html", action="store_true", help="Вывести автономную страницу с проекцией в stdout"
    )
    p.add_argument("--no-push", action="store_true", help="Отключить подталкивание под ёлку")
    a = p.parse_args()
    if a.activate and a.command != "play":
        p.error("--activate доступен только для play")
    console.JSON = a.json
    if a.html:
        if a.command not in ("inspect", "observe", "cameras", "preview"):
            p.error("--html доступен для просмотра камер")
        console.STREAM = sys.stderr
    if a.input and a.command not in ("inspect", "preview"):
        p.error("--input доступен только в inspect и preview")
    if a.command in ("check", "offline"):
        return check(a.command == "check")
    if a.command in ("preview", "play") and not 0 < a.speed <= 26:
        p.error("Скорость должна быть больше 0 и не выше 26 см/с")
    if a.command == "inspect" or (a.command == "preview" and a.input):
        if not a.input:
            p.error("Для inspect нужна папка --input")
        path = FIXTURES / a.input if str(a.input) in ("ring", "tree") else a.input
        if not (path / "frame.json").is_file():
            p.error(f"Не найден {path}/frame.json")
        meta = json.loads((path / "frame.json").read_text())
    else:
        if a.out is None:
            a.out = (
                ROOT.parent
                / "logs"
                / (time.strftime("%Y%m%d-%H%M%S") + "-" + a.command + "-" + str(os.getpid()))
            )
        if a.command == "play":
            if not 0 < a.seconds <= 420 or a.moves < 0:
                p.error("Время до 420 секунд, --moves от нуля")
            return play(a)
        path = a.out
        meta = snapshot(path, a.command in ("observe", "preview"), seconds=1.5)
        say("snapshot", **meta)
    ims, q, qs = folder_observation(path)
    o = still(Vision(), ims, q, qs)
    say("observation", path=str(path), **summary(o))
    if not a.input:
        (path / "vision.json").write_text(dump(summary(o)))
    run = None
    if a.command == "preview":
        run = preview(o, q, valid_joints(meta.get("q")), a.speed / 100, not a.no_push)
    if a.html:
        from stand.viewer import page

        print(page(path, o, q, qs, meta, run))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Сеанс прерван оператором.", file=sys.stderr)
        sys.exit(130)
    except BlockingIOError as exc:
        print("Стенд занят. " + str(exc), file=sys.stderr)
        sys.exit(2)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        print("Сеанс остановлен. " + type(exc).__name__ + " " + str(exc), file=sys.stderr)
        sys.exit(2)
