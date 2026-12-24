"""Measured virtual scheduling, ground-truth evaluator and replayable episode log."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from sorbonne.paths import ROOT, ART
from sorbonne.model import gap
from .control import DT
from .environment import due, ticks
from .participant import Participant
from .transfer import Transfer
from .gifts import Gifts


def encode(o):
    return json.dumps(
        o, default=lambda a: a.tolist(), ensure_ascii=False, allow_nan=False
    )


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def snapshot(obs, stamp, primary):
    if stamp is None:
        return {**obs, "image": None, "images": {}}
    # Keep the old path for the primary view, without saving it twice.
    paths = {
        k: f"frames/{stamp}.png" if k == primary else f"frames/{k}/{stamp}.png"
        for k in obs["images"]
    }
    return {**obs, "image": paths.get(primary), "images": paths}


def _save_rgb(path, rgb):
    Image.fromarray(rgb).save(path, compress_level=1)


class Record:
    def __init__(
        self, path, task, env, policy, limit, timeout, preview, save_frames=True
    ):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        self.path, self.task, self.env = path, task, env
        self.preview = preview
        self.blocked = 0
        self.decisions = 0
        self.dispatch = []
        self.steps = []
        self.latencies = []
        self.saved = set()
        cfg = env.scene.cfg
        self.primary = cfg.cameras[0] if cfg.cameras else None
        self.save_frames = save_frames and bool(cfg.cameras)
        if save_frames:
            (path / "frames").mkdir()
            for name in cfg.cameras[1:]:
                (path / "frames" / name).mkdir()
        self.writers = (
            ThreadPoolExecutor(max_workers=len(cfg.cameras))
            if self.save_frames and len(cfg.cameras) > 1
            else None
        )
        self.meta = dict(
            version=2,
            scene=str(ROOT),
            policy_sha256=digest(policy),
            calibration={
                n: digest(ART / n)
                for n in ("robot.json", "rig.json", "stand.json", "table.json")
            },
            source={
                p.name: digest(p)
                for p in Path(__file__).parent.iterdir()
                if p.suffix in (".py", ".cpp")
            },
            scenario=type(task).__name__,
            profile=getattr(task, "profile", None),
            mode=getattr(task, "mode", None),
            catalog=getattr(task, "catalog", None),
            seed=getattr(task, "seed", cfg.seed),
            engine=cfg.engine,
            quality=cfg.quality,
            background=(
                cfg.background if cfg.quality == "rtx-speed" and not cfg.led else "live"
            )
            if cfg.cameras
            else None,
            camera_profile=bool(
                cfg.cameras
                and cfg.quality == "rtx-speed"
                and not cfg.led
                and cfg.camera_profile
            ),
            cameras=cfg.cameras,
            primary_camera=self.primary,
            frames_saved=self.save_frames,
            hz=cfg.hz,
            physics_hz=cfg.physics_hz,
            policy_hz=env.policy_hz,
            camera_hz=env.camera_hz,
            camera_delay_ticks=env.lag,
            command_delay=env.command_delay,
            timeout_s=timeout,
            limit_s=limit,
            objects=task.props(),
        )
        (path / "manifest.json").write_text(encode(self.meta))

    def frame(self, stamp, q, rgb):
        if self.preview:
            self.preview(stamp, q, rgb)

    def observe(self, env):
        obs = env.observe()
        stamp = env.latest[0] if self.save_frames and env.latest is not None else None
        logged = snapshot(obs, stamp, self.primary)
        if stamp is not None and stamp not in self.saved:
            jobs = []
            for name, filename in logged["images"].items():
                args = self.path / filename, obs["images"][name]
                if self.writers:
                    jobs.append(self.writers.submit(_save_rgb, *args))
                else:
                    _save_rgb(*args)
            for job in jobs:
                job.result()
            self.saved.add(stamp)
        self.dispatch.append(dict(tick=env.tick, obs=logged))
        return obs

    def tick(self, env):
        c = env.controller
        self.task.update(env)
        self.blocked += int(c.blocked)
        self.steps.append(
            dict(
                tick=env.tick,
                q=c.x[:6].copy(),
                dq=c.v[:6].copy(),
                jaw_rad=c.x[6],
                width_m=gap(c.frames),
                reason=c.why,
                contacts=sorted(env.active),
                objects=env.scene.truth["objects"],
            )
        )

    def finish(self, status, wall, report=None):
        env = self.env
        for name, data in [("decisions", self.dispatch), ("steps", self.steps)]:
            (self.path / (name + ".jsonl")).write_text(
                "".join(encode(r) + "\n" for r in data)
            )
        events = [
            dict(tick=t, pair=pair, allowed=pair in self.task.allowed)
            for t, pair in env.contact_events
        ]
        (self.path / "contacts.json").write_text(encode(events))
        times = np.asarray(env.timing) * 1e3
        ok = status == "success"
        result = dict(
            status=status,
            success=ok,
            execution_s=self.task.success_at * DT if ok else None,
            precision_m=self.task.error,
            unwanted_contacts=sum(not e["allowed"] for e in events),
            diagnostics=dict(
                lift_m=self.task.lift,
                controller_blocks=self.blocked,
                controller_ms=np.percentile(times[:, 0], [50, 99, 100])
                if times.size
                else [],
                with_physics_ms=np.percentile(times[:, 1], [50, 99, 100])
                if times.size
                else [],
                physics_over_8ms=int(np.sum(times[:, 1] > 8)) if times.size else 0,
                policy_ms=np.percentile(np.array(self.latencies) * 1e3, [50, 99, 100])
                if self.latencies
                else [],
                ticks=env.tick,
                decisions=len(self.dispatch),
                missed_deadlines=sum(r.get("rejected") == "timeout" for r in self.dispatch),
                wall_s=wall,
            ),
        )
        if report is not None:
            result.update(report)
            result["execution_s"] = report.get("score_time_s", report["stop_tick"] * DT)
            result.pop("precision_m")
            result["diagnostics"].pop("lift_m")
        (self.path / "result.json").write_text(encode(result))
        return result


def _timed_call(worker, obs, started):
    # Both process adapters own one executor. Never enqueue a second image
    # while the first reply is still being produced.
    infer = worker._infer if isinstance(worker, Participant) else worker.infer
    command = infer(obs)
    return command, time.monotonic() - started


def episode(
    env,
    policy,
    output,
    *,
    task=None,
    timeout=0.25,
    limit=None,
    preview=None,
    save_frames=True,
    worker_class=Participant,
):
    task = task or Transfer()
    gift = hasattr(task, "finish") and hasattr(task, "attach")
    if limit is None:
        limit = task.DEFAULT_LIMIT_S if gift else 12.0
    if timeout <= 0 or limit <= 0 or not np.isfinite([timeout, limit]).all():
        raise ValueError("Timing")
    last = ticks(limit)
    task.limit_s = last * DT
    rec = Record(output, task, env, policy, limit, timeout, preview, save_frames)
    start = time.monotonic()
    env.on_tick, env.on_frame = rec.tick, rec.frame
    env.reset(rec.meta["objects"])
    if gift:
        task.attach(env)

    def live():
        return not task.terminal if gift else task.success_at is None

    status = "time_limit"

    def advance_to(k):
        while env.tick < min(k, last) and live():
            env.advance()

    try:
        try:
            worker = worker_class(policy, allow_finish=gift)
        except Exception as exc:
            status = f"startup_error: {exc}"
        else:
            with worker:
                while env.tick < last and live():
                    obs = rec.observe(env)
                    row = rec.dispatch[-1]
                    env.blocked = False
                    clock = time.monotonic()
                    try:
                        if gift and (isinstance(worker, Participant) or
                                     (hasattr(worker, "infer") and hasattr(worker, "pool"))):
                            pending = worker.pool.submit(_timed_call, worker, obs, clock)
                        else:
                            pending = None
                        if pending is None:
                            cmd, latency = worker.decide(obs, timeout)
                        else:
                            cmd, latency = pending.result(timeout)
                            if latency > timeout:
                                raise TimeoutError
                    except Exception as exc:
                        late = isinstance(exc, TimeoutError)
                        duration = (
                            timeout if late else min(time.monotonic() - clock, timeout)
                        )
                        advance_to(env.tick + ticks(duration))
                        if gift and late:
                            row.update(rejected="timeout", elapsed_s=duration)
                            # The active goal is unchanged. Drain the stale result
                            # before dispatching fresh observations to this worker.
                            while pending is not None and not pending.done() and env.tick < last and live():
                                env.advance()
                            if pending is not None and pending.done():
                                if pending.exception() is not None:
                                    status = f"policy_error: {pending.exception()}"
                                    break
                                _, elapsed = pending.result()
                                row["elapsed_s"] = elapsed
                                advance_to(row["tick"] + ticks(elapsed))
                            env.decision = max(env.decision + 1, env.tick * env.policy_hz // 125 + 1)
                            advance_to(due(env.decision, env.policy_hz))
                            continue
                        status = "timeout" if late else f"policy_error: {exc}"
                        row.update(rejected=status, elapsed_s=duration)
                        break
                    rec.latencies.append(latency)
                    arrival = env.tick + ticks(latency + env.command_delay)
                    row.update(command=cmd, elapsed_s=latency, arrival=arrival)
                    advance_to(arrival)
                    if not live() or env.tick >= last:
                        row.update(rejected="episode_over")
                        break
                    if cmd.get("finish") is True:
                        row.update(accepted=env.tick)
                        status = "finished"
                        break
                    env.set_target(**cmd)
                    row.update(accepted=env.tick)
                    env.decision = max(
                        env.decision + 1, env.tick * env.policy_hz // 125 + 1
                    )
                    advance_to(due(env.decision, env.policy_hz))
            if task.success_at is not None:
                status = "success"
        # Terminal events win before any staged command. The rest of the
        # physical stop is logged separately from time to task completion.
        if gift:
            report = task.finish(env, status)
            return rec.finish(status, time.monotonic() - start, report)
        env.stop()
        return rec.finish(status, time.monotonic() - start)
    finally:
        env.on_tick = env.on_frame = None
        env.scene.monitor = None
        if rec.writers:
            rec.writers.shutdown()


def _records(folder):
    with (folder / "decisions.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def observations(folder):
    """Restore full RGB bundles. Older logs contain only the primary frame."""
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    primary = next(iter(meta["cameras"]), None)
    for entry in _records(folder):
        obs = entry["obs"]
        for field in ("q", "dq", "q_image"):
            if obs[field] is not None:
                obs[field] = np.array(obs[field])
        if "images" not in obs:
            obs["images"] = {primary: obs["image"]} if obs["image"] is not None else {}
        for name, filename in obs["images"].items():
            with Image.open(folder / filename) as image:
                obs["images"][name] = np.array(image)
        obs["image"] = obs["images"].get(primary)
        yield entry


def replay(env, folder):
    """Reuse recorded admission ticks, ignoring host timing and new policy inference."""
    path = Path(folder)
    meta = json.loads((path / "manifest.json").read_text())
    if meta["engine"] != env.scene.cfg.engine:
        raise ValueError("Engine changed")
    env.reset(meta["objects"])
    for row in _records(path):
        if "accepted" in row:
            env.advance(row["accepted"] - env.tick)
            if not row["command"].get("finish"):
                env.set_target(**row["command"])
    log = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    result = json.loads((path / "result.json").read_text())
    if "stop_tick" in result:
        end = result["stop_tick"]
    elif result["status"] == "success":
        end = round(result["execution_s"] / DT)
    elif log and log[-1]["reason"] == "cancel":
        end = len(log)
        while end and log[end - 1]["reason"] == "cancel":
            end -= 1
    else:
        end = len(log)
    env.advance(end - env.tick)
    env.stop()
    if "stop_tick" in result:
        env.advance(len(log) - env.tick)
    if not log:
        return 0.0
    if env.tick != len(log):
        raise AssertionError((env.tick, len(log)))
    return max(
        [float(np.max(abs(env.controller.x[:6] - log[-1]["q"])))]
        + [
            float(np.max(abs(obj["pose"] - log[-1]["objects"][k]["pose"])))
            for k, obj in env.scene.truth["objects"].items()
        ]
    )


def aggregate(results):
    if results and "score" in results[0]:
        return dict(
            total_time_s=sum(r["execution_s"] for r in results),
            points=sum(r["score"] for r in results),
            possible=sum(r["maximum"] for r in results),
            perfect=sum(r["success"] for r in results),
            partial=sum(0 < r["score"] < r["maximum"] for r in results),
            attempts=len(results),
        )
    success = [r for r in results if r["success"]]
    return dict(
        success_rate=len(success) / len(results),
        execution_s=float(np.mean([r["execution_s"] for r in success]))
        if success
        else None,
        precision_m=float(np.mean([r["precision_m"] for r in success]))
        if success
        else None,
        unwanted_contacts=sum(r["unwanted_contacts"] for r in results),
    )
