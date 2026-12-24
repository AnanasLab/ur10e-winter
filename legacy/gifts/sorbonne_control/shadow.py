"""Read-only live run. The only output of policy inference is a local journal."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time
from threading import Event, Thread
import numpy as np
from .participant import Participant
from .readout import rtde, jaw_socket, read_jaw
from .station import Station, DELAYS

now = time.monotonic
ROOT = Path(__file__).resolve().parents[1]


def encode(x):
    return json.dumps(x, default=lambda v: v.tolist(), allow_nan=False)


def stats(ts):
    if len(ts) < 2:
        return dict(count=len(ts))
    dt = np.diff(ts)
    return dict(
        count=len(ts),
        hz=round(1.0 / np.mean(dt), 3),
        dt_ms=np.percentile(dt * 1000, [50, 99, 100]).round(4).tolist(),
    )


class Live:
    """One clock for the host, separate timestamps for URControl and each camera."""

    def __init__(self, camera="wrist", all_views=True, controller_feedback=False):
        self.controller_feedback = controller_feedback
        self.sampler = None
        self.station = Station(camera=camera)
        self.camera = camera
        self.all_views = all_views
        self.stop = Event()
        self.errors = []
        self.feeds = {}
        self.captures = {}
        self.samples = deque(maxlen=500 * 120)
        self.grip_error = None
        self.jaw_time = None
        self.jaw_samples = deque(maxlen=2400)
        self.last_frame = None
        self.rejected = 0
        self.closed = False

    def _thread(self, fn):
        def loop():
            try:
                fn()
            except Exception as exc:
                self.errors.append(exc)
                self.stop.set()

        t = Thread(target=loop, name=fn.__name__, daemon=True)
        t.start()
        self.workers.append(t)
        return t

    def _robot(self):
        with rtde() as reader:
            self.version = reader.version
            while not self.stop.is_set():
                sample = reader.read()
                if (
                    self.samples
                    and sample["controller_s"] <= self.samples[-1]["controller_s"]
                ):
                    raise ValueError("Non-monotonic URControl time")
                self.station.telemetry(sample["received_s"], sample)
                self.samples.append(sample)

    def _record(self, state):
        with self.station.lock:
            self.jaw_samples.append((now(), state["POS"], state["FLT"]))
            self.station.gripper(state)
            self.jaw_time = self.jaw_samples[-1][0]

    def _sampler(self):
        from .jaw_feedback import collect

        collect(self.samples, self._record)
        if not self.jaw_samples:
            raise RuntimeError("Missing controller feedback")

    def _jaw(self):
        try:
            with jaw_socket() as s, s.makefile("rb") as f:
                s.settimeout(0.3)
                while not self.stop.is_set():
                    state = read_jaw(s, f)
                    self._record(state)
                    self.stop.wait(0.05)
        except (OSError, ValueError) as exc:
            self.grip_error = f"{type(exc).__name__}: {exc}"
            with self.station.lock:
                self.station.width = None

    def __enter__(self):
        self.workers = []
        try:
            self._thread(self._robot)
            if not self.controller_feedback:
                self._thread(self._jaw)
            self._open_cameras()
            until = now() + 8
            while now() < until:
                self.check()
                if self.samples and all(
                    v.frame is not None for v in self.feeds.values()
                ):
                    if self.update():
                        if (
                            self.controller_feedback
                            and self.sampler is None
                            and len(self.samples) >= 100
                        ):
                            self.sampler = self._thread(self._sampler)
                        if self.grip_error or self.jaw_time:
                            return self
                time.sleep(0.02)
            raise TimeoutError("No synchronized camera and arm snapshots")
        except BaseException:
            self.close()
            raise

    def _open_cameras(self):
        # The existing driver selects calibrated USB serials, not /dev/video numbers.
        sys.path.insert(0, str(Path.home() / "chess-play/current/live"))
        try:
            from cameras import Feed, camera_service_idle, video_path
            from camera_rig import DEVICES, BY_SERIAL, NATIVE_SIZES
        finally:
            sys.path.pop(0)
        service = Path("/run/user") / str(os.getuid()) / "sorbonne-camera.sock"
        if service.exists() and not camera_service_idle():
            raise RuntimeError("Camera service busy")
        import cv2

        cv2.setNumThreads(1)
        for i in (1, 0, 2, 3):
            k = BY_SERIAL[DEVICES[i]["serial"]]
            if not self.all_views and k != self.camera:
                continue
            path = video_path(i)
            f = Feed(i, NATIVE_SIZES[i], 15)
            self.feeds[k] = f
            f.read(timeout=10)
            if tuple(f.profile[:2]) != NATIVE_SIZES[i]:
                raise ValueError((k, f.profile))
            self.captures[k] = deque(maxlen=3600)

            class Sink:
                def push(_, stamp, im, times=self.captures[k]):
                    times.append(stamp)

            f.sink = Sink()
            print("RGB", k, path, f.profile, flush=True)

    def check(self):
        if self.errors:
            raise RuntimeError("Reader failed") from self.errors[0]
        if self.samples and now() - self.samples[-1]["received_s"] > 0.04:
            raise TimeoutError("Stale RTDE sample")

    def update(self):
        self.check()
        f = self.feeds[self.camera].frame
        if not f:
            return False
        t, bgr = f
        if t == self.last_frame:
            return self.station.frame is not None
        self.last_frame = t
        rgb = bgr[:, :, ::-1]
        if self.feeds[self.camera].i in (0, 1):
            rgb = rgb[::-1, ::-1]
        if not self.station.image(rgb, t, max_bracket=0.008):
            self.rejected += 1
            return False
        return True

    def observe(self):
        self.update()
        for k, f in self.feeds.items():
            current = f.frame
            if current is None or now() - current[0] > 0.35:
                raise TimeoutError("Stale video: " + k)
        s = self.station
        with s.lock:
            t = now()
            if self.jaw_time is None or t - self.jaw_time > 0.25:
                s.width = None
            if s.frame is None or t - s.frame[0] > 0.35:
                raise TimeoutError("Stale synchronized image")
            if t - s.history[-1][0] > 0.04:
                raise TimeoutError("Stale robot state")
            self.arm_time = s.history[-1][0]
            return s.observe(t, allow_missing_width=not self.controller_feedback)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.sampler:
            self.sampler.join(14)
        self.stop.set()
        for f in self.feeds.values():
            f.close()
        for t in self.workers:
            t.join(4)

    def __exit__(self, *args):
        self.close()


def run(
    folder, seconds=15.0, camera="wrist", all_views=True, controller_feedback=False
):
    """Run only the bundled, trusted reference. No transport consumes its actions."""
    import cv2 as cv

    if not 0 < seconds <= (6 if controller_feedback else 100):
        raise ValueError("Invalid acquisition duration")
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    images = folder / "frames"
    images.mkdir(mode=0o700)
    live = Live(camera, all_views, controller_feedback)
    policy = ROOT / "examples/transfer.py"
    records = []
    error = None
    pending = deque()

    def save(index, rgb):
        t = now()
        if not cv.imwrite(
            str(images / f"{index}.png"),
            rgb[:, :, ::-1],
            [cv.IMWRITE_PNG_COMPRESSION, 1],
        ):
            raise IOError("Cannot record RGB")
        return now() - t

    writes = []
    try:
        with ThreadPoolExecutor(2) as writer, Participant(policy) as worker, live:
            start = now()
            end = start + seconds
            due = start
            last = None
            while due < end - 1e-6:
                time.sleep(max(0, due - now()))
                if now() >= end:
                    break
                obs = live.observe()
                stamp, _, _, arrival = live.station.frame
                index = round(arrival * 1e9)
                cmd, elapsed = worker.decide(obs, 0.25)
                live.check()
                # Never call step(), set_target(), or a transport with a proposal.
                if last != index:
                    while pending and pending[0].done():
                        writes.append(pending.popleft().result())
                    if len(pending) >= 8:
                        raise TimeoutError("Image recorder fell behind")
                    pending.append(writer.submit(save, index, obs["image"]))
                    last = index
                records.append(
                    dict(
                        arm_s=live.arm_time,
                        observation_s=obs["time"] + live.station.origin,
                        exposure_s=stamp,
                        receipt_s=arrival,
                        obs={**obs, "image": f"frames/{index}.png"},
                        proposal=cmd,
                        elapsed_s=elapsed,
                    )
                )
                due = (
                    start
                    + max(round((due - start) * 15) + 1, int((now() - start) * 15) + 1)
                    / 15
                )
            time.sleep(max(0, end - now()))
            live.check()
        writes.extend(job.result() for job in pending)
        if live.errors:
            raise RuntimeError("Acquisition failed") from live.errors[0]
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        rows = list(live.samples)
        if "start" in locals():
            runrows = [s for s in rows if start <= s["received_s"] < end]
        else:
            start = 0.0
            end = now()
            runrows = rows
        for name, data in [("decisions", records), ("rtde", rows)]:
            (folder / (name + ".jsonl")).write_text(
                "".join(encode(r) + "\n" for r in data)
            )
        stamps = {
            k: [t for t in ts if start <= t < end] for k, ts in live.captures.items()
        }
        (folder / "captures.json").write_text(
            encode(dict(video=stamps, grip=list(live.jaw_samples)))
        )
        result = dict(
            mode="observation_only",
            error=error,
            arm_version=getattr(live, "version", None),
            camera=camera,
            lag_estimate_s=DELAYS[camera],
            policy=policy.name,
            controller_feedback=controller_feedback,
            requested_seconds=seconds,
            jaw=live.grip_error or ("POS" if live.jaw_time else "unavailable"),
            widths=sum(r["obs"]["gripper_width"] is not None for r in records),
            frames={k: stats(ts) for k, ts in stamps.items()},
            rejected_exposures=live.rejected,
            unique_images=len(set(r["receipt_s"] for r in records)),
            policy_calls=stats([r["observation_s"] for r in records]),
        )
        if writes:
            result["png_ms"] = np.percentile(np.array(writes) * 1000, [50, 99, 100])
        if live.jaw_samples:
            ts, pos, faults = zip(*live.jaw_samples)
            result.update(
                jaw_feedback=stats(ts),
                pos_range=[min(pos), max(pos)],
                faults=sorted(set(faults)),
            )
        if rows:
            result.update(
                final_idle=not rows[-1]["running"] and rows[-1]["normal"],
                full_peak_abs_dq=float(np.max(np.abs([r["v"] for r in rows]))),
            )
        if records:
            measured = [
                r["obs"]["gripper_width"] * 1000
                for r in records
                if r["obs"]["gripper_width"] is not None
            ]
            if measured:
                result["width_mm"] = [min(measured), max(measured)]
            result["image_age_ms"] = np.percentile(
                [r["obs"]["image_age"] * 1000 for r in records], [50, 99, 100]
            )
            result["inference_ms"] = np.percentile(
                [r["elapsed_s"] * 1000 for r in records], [50, 99, 100]
            )
        if runrows:
            tc = np.array([r["controller_s"] for r in runrows])
            result.update(
                rtde=stats(tc),
                receipt=stats([r["received_s"] for r in runrows]),
                missing_rtde=int(np.sum(np.maximum(np.rint(np.diff(tc) * 500) - 1, 0))),
                peak_abs_dq=float(np.max(np.abs([r["v"] for r in runrows]))),
                joint_span_rad=float(np.ptp([r["q"] for r in runrows], axis=0).max()),
                running_samples=sum(r["running"] for r in runrows),
            )
        (folder / "result.json").write_text(encode(result))
        print(encode(result), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seconds", type=float, default=15.0)
    cli.add_argument("--camera", choices=list(DELAYS), default="wrist")
    cli.add_argument("--single", action="store_true")
    cli.add_argument(
        "--read-jaw-on-controller",
        action="store_true",
        help="Run the fixed POS/FLT measurement program once on the idle robot",
    )
    a = cli.parse_args()
    if a.read_jaw_on_controller and a.seconds > 6:
        cli.error("Use --seconds 6 or less for the short POS/FLT program")
    if not 0 < a.seconds <= 100:
        cli.error("Use a bounded capture up to 100 s")
    run(a.folder, a.seconds, a.camera, not a.single, a.read_jaw_on_controller)
