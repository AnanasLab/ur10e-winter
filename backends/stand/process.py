"""Stand-only process boundary. The controller owns UR I/O; no pixels or files
from the project enter it. All connections are private, inherited at spawn.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.reduction import DupFd
import os
from pathlib import Path
from threading import Event, Thread
import time

from runtime.stand import Proxy
from sorbonne_control.api import OBSERVATION_FIELDS, validate_observation


class _Lease:
    """Keep the original flock alive through shutdown even if Desk disappears."""
    def __init__(self, lock):
        self.lock = lock

    def __getstate__(self):
        # Called inside spawn. Transfer a duplicate, never reopen the file.
        return DupFd(self.lock.fileno())

    def __setstate__(self, handle):
        self.lock = os.fdopen(handle.detach(), "a")


def _metadata(src, cameras):
    rows = src.latest()
    if src.stopped or src.archive.error or src.archive.closed:
        raise RuntimeError("Stand observation or recording stopped")
    result = {}
    for key in ("state", *cameras):
        if key in src.errors:
            raise RuntimeError(f"Stand feed stopped: {key}")
        if key in rows:
            # Preserve source timestamps and sequence numbers, never refresh
            # age on IPC arrival. Presence of depth defines the public schema.
            result[key] = {k: (None if k in ("rgb", "depth") else v)
                           for k, v in rows[key].items()}
    return result


def _pixels(src, obs):
    # The 30 s history keeps immutable exposures. Never pair pose n with n+1.
    with src.condition:
        for key, frame in obs["frames"].items():
            row = next((r for r in reversed(src.rows[key]) if r["seq"] == frame["seq"]), None)
            if row is None:
                raise RuntimeError(f"Missing exposure {key} #{frame['seq']}")
            obs["images"][key] = row["rgb"]
            if key in obs["depth"]:
                obs["depth"][key] = row["depth"]
    # Validate outside the history lock and the servo process. Preserve the
    # private frame index for recording, and the simulator's immutable arrays.
    fields = {k: obs[k] for k in OBSERVATION_FIELDS}
    cameras = tuple(obs["frames"])
    if set(fields["images"]) != set(cameras):
        raise ValueError("Missing physical camera")
    fields["image"] = next(iter(fields["images"].values()), None)
    obs.update(validate_observation(fields, cameras))
    obs["image"] = next(iter(obs["images"].values()), None)
    return obs


class _Feed:
    """The RTDE thread never waits for a pipe, UI, archive, or policy."""
    def __init__(self, rx, events):
        self.events = events
        self.errors = {}
        self.stopped = False
        self.packet = None
        ready = Event()

        def receive():
            try:
                while True:
                    self.packet = rx.recv()
                    ready.set()
            except (EOFError, OSError):
                pass
            finally:
                self.stopped = True
                ready.set()

        Thread(target=receive, name="stand-health", daemon=True).start()
        if not ready.wait(5):
            raise TimeoutError("Нет данных от процесса наблюдения")

    def feed_status(self):
        return {key: {} for key in self.latest()}

    def latest(self):
        packet = self.packet
        now = time.monotonic()
        if self.stopped or packet is None or not 0 <= now - packet[0] <= .040:
            raise RuntimeError("Потеряна связь с процессом наблюдения")
        return {k: dict(v, age=now-v["t"]) for k,v in packet[1].items()}

    @contextmanager
    def attempt_video(self, cameras):
        self.events.send(("record", True))
        self.events.recv()
        try:
            yield
        finally:
            self.events.send(("record", False))
            self.events.recv()


class _Project:
    def __init__(self, pipe, feed, cancel):
        self.pipe, self.feed, self.cancel = pipe, feed, cancel
        self.p = self
        self.pool = ThreadPoolExecutor(1)
        self.finished = Event()

    def poll(self):
        return 1 if self.feed.stopped or self.cancel.value else None

    def infer(self, obs):
        self.pipe.send(obs)
        while not self.finished.is_set() and self.poll() is None:
            if self.pipe.poll(.025):
                ok, result = self.pipe.recv()
                if not ok:
                    raise RuntimeError(result)
                return result
        raise RuntimeError("Participant disconnected")


def _pin_servo():
    """Only the physical worker may enter the reserved cpuset, before any I/O."""
    value = os.environ.get("WINTER_SERVO_CPU")
    if value is None:
        return None
    try:
        cpu = int(value)
        group = Path(f"/winterdesk-cpu{cpu}.service")
        current = Path("/proc/self/cgroup")
        if current.read_text().strip() != f"0::{group}/desk":
            raise ValueError("unexpected parent cgroup")
        servo = Path("/sys/fs/cgroup") / group.name / "servo"
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if ((servo / "cpuset.cpus.partition").read_text().strip() != "isolated"
                or (servo / "cpuset.cpus.effective").read_text() != siblings.read_text()
                or cpu in os.sched_getaffinity(0)):
            raise ValueError("core not isolated")
        (servo / "cgroup.procs").write_text(f"{os.getpid()}\n")
        os.sched_setaffinity(0, {cpu})
        if (os.sched_getaffinity(0) != {cpu}
                or current.read_text().strip() != f"0::{group}/servo"):
            raise ValueError("affinity mismatch")
        return cpu
    except (OSError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Недоступно выделенное ядро сервоконтура {value}: {exc}") from exc


def _controller(factory, cameras, mode, limit, recovery, health, events, calls, cancel, lease):
    # Spawn a clean interpreter, with no inherited camera, archive or UR sockets.
    def log(kind, **fields):
        events.send(("log", (kind, fields)))
        if kind == "start":
            events.recv()

    try:
        cpu = _pin_servo()
        events.send(("ready", os.getpid()))
        feed = _Feed(health, events)
        feed.latest()
        if cancel.value:
            raise RuntimeError("Допуск отменён")
        hw = factory(feed, cameras)
        if recovery:
            hw.resume_idle = True
        proc = _Project(calls, feed, cancel)
        try:
            proxy = Proxy(hw, cameras, limit, log)
            log("controller", pid=os.getpid(), parent=os.getppid(), **({"cpu": cpu} if cpu is not None else {}))
            result = proxy.run(proc, mode)
            terminal = proxy.terminal_obs if mode == "gym" and not proxy.terminal_pending else None
            events.send(("done", (result, terminal, proxy.step_info)))
        finally:
            proc.finished.set()
            proc.pool.shutdown(wait=True, cancel_futures=True)
    except BaseException as exc:
        events.send(("error", str(exc) or type(exc).__name__))
    finally:
        calls.close()
        events.close()
        health.close()
        if lease is not None:
            lease.lock.close()


def run_stand(factory, src, proc, cameras, mode, limit, log, stop=None, resume_idle=False):
    """Run only after the existing operator gate. Never retry a failed session."""
    if mode not in ("gym", "policy"):
        raise ValueError("Unsupported stand mode")
    if stop is not None and stop.is_set():
        raise RuntimeError("Допуск отменён")
    # A recovered observation stream is valid only for a new attempt.
    epoch = getattr(src, "telemetry_epoch", None)
    ctx = get_context("spawn")
    cancel = ctx.RawValue("b", 0)
    rx, tx = ctx.Pipe(duplex=False)
    events, child_events = ctx.Pipe()
    calls, child_calls = ctx.Pipe()
    lease = _Lease(src.station_lock) if hasattr(src, "station_lock") else None
    worker = ctx.Process(name="WinterServo", target=_controller,
                         args=(factory, cameras, mode, limit, resume_idle,
                               rx, child_events, child_calls, cancel, lease))
    finish = Event()
    failures = []

    def health():
        try:
            while not finish.is_set():
                if (stop is not None and stop.is_set()) or proc.p.poll() is not None:
                    raise RuntimeError("Participant disconnected")
                stamp = time.monotonic()
                metadata = _metadata(src, cameras)
                if getattr(src, "telemetry_epoch", None) != epoch:
                    raise RuntimeError("Связь с рукой прерывалась во время попытки")
                tx.send((stamp, metadata))
                finish.wait(.003)
        except Exception as exc:
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                failures.append(str(exc))
            cancel.value = 1
        finally:
            tx.close()

    with ExitStack() as stack:
        for pipe in (rx, tx, events, calls, child_events, child_calls):
            stack.callback(pipe.close)
        worker.start()
        rx.close()
        child_events.close()
        child_calls.close()
        pump = Thread(target=health, name="stand-heartbeat", daemon=True)
        pending = video = None
        try:
            hello = events.recv() if events.poll(25) else None
            if hello and hello[0] == "error":
                raise RuntimeError(hello[1])
            if hello != ("ready", worker.pid):
                raise RuntimeError("Сервоконтур не подтвердил запуск")
            pump.start()
            while True:
                ready = wait([events, calls], timeout=.002 if pending else .1)
                if events in ready:
                    kind, data = events.recv()
                    if kind == "log":
                        name, fields = data
                        log(name, **fields)
                        if name == "start":
                            events.send(True)
                    elif kind == "record":
                        if data:
                            video = ExitStack()
                            video.enter_context(src.attempt_video(cameras))
                        else:
                            video.close()
                            video = None
                        events.send(True)
                    elif kind == "error":
                        if failures and failures[0] != data:
                            data += " · " + failures[0]
                        raise RuntimeError(data)
                    elif kind == "done":
                        result, terminal, info = data
                        if terminal is not None:
                            expired = result["termination"] == "time_limit"
                            proc.terminal(_pixels(src, terminal),
                                          (0., not expired, expired, dict(info, status=result["termination"], score=None)))
                        return result
                    else:
                        raise RuntimeError("Invalid controller event")
                if calls in ready:
                    if pending is not None:
                        raise RuntimeError("Concurrent policy requests")
                    pending = proc.pool.submit(proc.infer, _pixels(src, calls.recv()))
                if pending is not None and pending.done():
                    try:
                        reply = True, pending.result()
                    except Exception as exc:
                        reply = False, str(exc)
                    calls.send(reply)
                    pending = None
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            raise RuntimeError("Оборвалась связь с сервоконтуром") from exc
        finally:
            cancel.value = 1
            finish.set()
            events.close()
            calls.close()
            try:
                if video is not None:
                    video.close()
            finally:
                # The controller owns the existing exit and rest checks. No
                # automatic respawn or forced interruption of an active session.
                worker.join()
                if pump.ident is not None:
                    pump.join()
                worker.close()
