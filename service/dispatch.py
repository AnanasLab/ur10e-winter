"""Organizer entry point. Backends and station access are never project options."""
import argparse
import bisect
import json
import math
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from runtime.history import encode
from service.projects import validate, sha


def confirm(meta, digest, limit):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise PermissionError("Real runs require an operator terminal")
    print("UR10e • ФИЗИЧЕСКОЕ ДВИЖЕНИЕ", json.dumps({
        k:meta[k] for k in ("team","task","entry","mode","cameras")}), limit, "s", digest)
    from sorbonne_control.control import PROFILE
    print(f"Профиль Winter • {PROFILE.joint_speed} рад/с на ось • "
          f"{PROFILE.joint_accel:g} рад/с² • TCP до {PROFILE.tcp_speed} м/с")
    print("Допуск включает автоматический возврат в HOME (J5 = 90°) до начала попытки. После возврата — пауза 2,5 с, проверка покоя и полное раскрытие захвата. Если рука уже в HOME, пауза пройдёт после раскрытия. Проверьте свободный путь, пустой захват и место для раскрытия.")
    token = "UR10e " + digest[:12]
    if input("После допуска стенда оператором введите " + token + " > ") != token:
        raise PermissionError("No motion authorization")


def playback(proc, path, cameras, limit, log):
    from backends.replay import Replay
    count = 0
    with Replay(path) as r:
        streams = r.streams
        primary = streams[cameras[0] if cameras else "state"]
        start = r.info["start"]
        for frame in primary:
            now = frame.get("arrival", frame["t"])
            if now-start > limit:
                break
            rows = {}
            for k in ["state", *cameras]:
                seq = streams[k]
                i = bisect.bisect_right(seq, now, key=lambda a:a.get("arrival", a["t"]))
                if not i:
                    break
                rows[k] = r._row(seq[i-1])
            if len(rows) != len(cameras)+1 or any(rows[k]["q_image"] is None for k in cameras):
                continue
            if now-rows["state"]["t"] > .04 or any(now-rows[k]["t"] > .35 for k in cameras):
                continue
            from runtime.stand import observation
            obs = observation(rows, cameras, start, now, rows["state"].get("gripper_width"))
            cmd, latency = proc.decide(obs,.25)
            log("proposal", t=obs["time"], width=obs["gripper_width"], latency=latency, request=cmd)
            count += 1
            if cmd.get("finish"):
                break
    if not count:
        raise RuntimeError("No usable synchronized observations")
    return dict(observations=count, executed=0)


def execute(root, meta, args, log, observer=None, *, stop=None):
    from service.worker import Project
    from runtime.stand import Proxy
    cameras = meta["cameras"]
    with ExitStack() as stack:
        if args.backend == "replay":
            if meta["mode"] != "policy":
                raise ValueError("Read-only replay only supports policy")
            return playback(stack.enter_context(Project(root)), args.recording, cameras, args.limit, log)
        render = None
        if args.backend == "ursim":
            from backends.stand.virtual import sandbox, Virtual
            from sorbonne_control import Env
            from sorbonne_control.control import poses
            from scenarios import make
            if cameras:
                env = stack.enter_context(Env(views=cameras))
                env.reset(make(meta["task"],args.seed).props())
                def render(x):
                    return env.scene.capture(*env.scene.exposure(poses(x)))
            else:
                render = lambda x: {}
            hw = Virtual(stack.enter_context(sandbox(args.out)))
        elif args.backend == "real":
            from backends.stand.hardware import Hardware
            from backends.real import Observer
            if observer is None:
                observer=stack.enter_context(Observer(recording=args.out/'session.sqlite'))
            if not observer.archive:raise RuntimeError('No session archive')
            from backends.stand.process import run_stand
        else:
            raise ValueError(args.backend)
        log_path = args.out / 'participant.log' if getattr(args, 'capture_output', False) else None
        proc = stack.enter_context(Project(root, log_path=log_path))
        if args.backend == 'real':
            proc.archive=observer.archive
            from video.winter_video import schedule
            archive = observer.archive
            run = args.out.name
            export = partial(schedule, archive.path, args.out, run)
            archive.put('attempt',time.monotonic(),dict(project=meta,run=run))
            try:
                result = run_stand(Hardware, observer, proc, cameras, meta["mode"],
                                   args.limit, log, stop, getattr(args, "resume_idle", False))
            except BaseException as exc:
                archive.put('abort',time.monotonic(),dict(run=run,error=str(exc)),on_commit=export)
                raise
            archive.put('result',time.monotonic(),dict(run=run,**result),on_commit=export)
            return result
        proxy=Proxy(hw,cameras,args.limit,log,render)
        if stop is not None:
            proxy.closed = stop
        result=proxy.run(proc,meta["mode"])
        if meta['mode']=='gym' and proxy.terminal_obs is not None and not proxy.terminal_pending:
            expired=result['termination']=='time_limit'
            proc.terminal(proxy.terminal_obs,(0.,not expired,expired,
                    dict(proxy.step_info,status=result['termination'],score=None)))
        return result


def dispatch(args,observer=None):
    if not math.isfinite(args.limit) or not 0 < args.limit <= 420:
        raise ValueError("Invalid episode limit")
    if (args.backend == "replay") != (args.recording is not None):
        raise ValueError("Use --recording only with replay")
    record_session = getattr(args, "record_session", False)
    if record_session and args.backend != "isaac":
        raise ValueError("--record-session only applies to Isaac simulation")
    if args.backend == "isaac":
        from service.judge import judge
        return judge(args.project, args.out, [args.seed], args.limit,
                     capture_output=getattr(args, 'capture_output', False),
                     record_session=record_session)
    blob = args.project.read_bytes()
    digest = sha(blob)
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    root = args.out / "project"
    meta = validate(blob, root)
    summary = dict(backend=args.backend, ranked=False, team=meta["team"], task=meta["task"],
                   mode=meta["mode"], cameras=meta["cameras"], sha256=digest, limit=args.limit)
    if args.backend == "ursim":
        summary.update(seed=args.seed, jaw="virtual", cameras_source="Isaac at rest, static objects")
    try:
        if args.backend == "real":
            confirm(meta, digest, args.limit)
        with (args.out/"events.jsonl").open("x") as stream:
            def log(event, **details):
                print(encode(dict(event=event, **details)), file=stream, flush=True)
            result = execute(root, meta, args, log, observer)
        summary.update(status="finished", **result)
    except BaseException as e:
        summary.update(status="aborted", reason=type(e).__name__+" "+str(e)[:500])
        raise
    finally:
        (args.out/"summary.json").write_text(encode(summary))
        print(encode(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--backend", choices=("isaac","replay","ursim","real"), default="isaac")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=float, default=420.)
    p.add_argument("--recording", type=Path)
    p.add_argument("--capture-output", action="store_true", help="Save up to 1 MiB of participant output")
    p.add_argument("--record-session", action="store_true",
                   help="Save the full Isaac SQLite session including lossless camera frames")
    dispatch(p.parse_args())
