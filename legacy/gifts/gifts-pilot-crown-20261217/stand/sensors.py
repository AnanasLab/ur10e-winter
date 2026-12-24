"""Camera-only startup does not need the robot. Optional output-only RTDE, no scripts."""

import contextlib, fcntl, sys, os, json, time, argparse
from pathlib import Path
from collections import deque
import numpy as np
import cv2 as cv
from sorbonne_control.station import DELAYS, hermite
from sorbonne.model import RIG

NOW = time.monotonic
DEFAULT_LIVE = Path.home() / "chess-play/current/live"


def valid_joints(q):
    # A powered-off controller can return six zeros, even at exposure time.
    if q is None:
        return False
    a = np.asarray(q, dtype=float)
    return a.shape == (6,) and np.isfinite(a).all() and bool(np.any(a))


@contextlib.contextmanager
def station_lock():
    with (Path.home() / "basketball/.policy.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Frames:
    def __init__(self, size):
        self.size = tuple(size)
        self.samples = deque(maxlen=7)

    def push(self, t, im):
        if im.shape[1::-1] == self.size:
            self.samples.append((t, im))


class Rig:
    def __init__(self, live=DEFAULT_LIVE):
        self.live = Path(live)
        self.feeds = {}
        self.errors = {}
        self.rings = {}
        self.pending = {}

    def recover(self, now):
        # A V4L2 stream may begin delivering valid RGB after its initial
        # read timed out. Keep listening and join it on the first fresh frame.
        for name, frames in list(self.pending.items()):
            if frames.samples and now - frames.samples[-1][0] < 0.28:
                self.rings[name] = self.pending.pop(name)
                self.errors.pop(name, None)

    def __enter__(self):
        sys.path.insert(0, str(self.live))
        try:
            from cameras import Feed, video_path, camera_service_idle
            from camera_rig import BY_SERIAL, NATIVE_SIZES, DEVICES
        finally:
            sys.path.pop(0)
        service = Path("/run/user") / str(os.getuid()) / "sorbonne-camera.sock"
        if service.exists() and not camera_service_idle():
            raise RuntimeError("Камеры заняты другим сеансом, сервис не изменялся.")
        try:
            for i in (1, 0, 2, 3):
                k = BY_SERIAL[DEVICES[i]["serial"]]
                try:
                    video_path(i)
                    if list(NATIVE_SIZES[i]) != RIG[k]["size"]:
                        raise ValueError("несовместимое разрешение")
                    f = Feed(i, NATIVE_SIZES[i], 15)
                    self.feeds[k] = f
                    f.sink = self.pending[k] = Frames(NATIVE_SIZES[i])
                    im = f.read(timeout=4.0)
                    if im.shape[1::-1] != NATIVE_SIZES[i]:
                        raise ValueError("несовместимый профиль")
                    self.rings[k] = self.pending.pop(k)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.errors[k] = str(exc)
            until = NOW() + 2.5
            while self.feeds and NOW() < until:
                self.recover(NOW())
                if self.rings and min(len(r.samples) for r in self.rings.values()) >= 6:
                    break
                time.sleep(0.015)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        for f in self.feeds.values():
            f.stop.set()
        for f in self.feeds.values():
            f.close()
        self.feeds.clear()

    def __exit__(self, *a):
        self.close()

    def bundle(self, after=None):
        at = NOW()
        self.recover(at)
        frames = {
            k: [
                (t - DELAYS[k], im)
                for t, im in r.samples.copy()
                if at - t < 0.28 and (after is None or t - DELAYS[k] >= after)
            ]
            for k, r in self.rings.items()
        }
        frames = {k: data for k, data in frames.items() if data}
        if not frames:
            return {}, {}
        target = min(seq[-1][0] for seq in frames.values())
        images = {}
        times = {}
        for k, seq in frames.items():
            t, im = min(seq, key=lambda s: abs(s[0] - target))
            if self.feeds[k].i in (0, 1):
                im = im[::-1, ::-1]
            images[k] = np.ascontiguousarray(im[:, :, ::-1])
            times[k] = t
        return images, times


def read_still():
    from sorbonne_control.readout import rtde

    with rtde() as f:
        samples = [f.read() for _ in range(115)]
    return samples


def stationary_exposure(samples, times):
    """Interpolate whenever the exposure is bracketed by measured telemetry."""
    if not samples:
        return {}
    values = [(d["received_s"], d["q"], d["v"]) for d in samples]
    stamps = np.array([v[0] for v in values])
    qs = {}
    for k, t in times.items():
        i = np.searchsorted(stamps, t)
        if 0 < i < len(values) and stamps[i] - stamps[i - 1] < 0.012:
            qs[k] = hermite(values[i - 1], values[i], t)
    return qs


def snapshot(dst, arm=False, seconds=1):
    dst.mkdir(exist_ok=False, parents=True)
    with station_lock(), Rig() as cameras:
        counts = {k: f.count for k, f in cameras.feeds.items()}
        begin = NOW()
        for _ in range(max(1, int(seconds * 15))):
            time.sleep(1 / 15)
        span = NOW() - begin
        speeds = {k: round((f.count - counts[k]) / span, 2) for k, f in cameras.feeds.items()}
        rows = []
        status = "not_requested"
        if arm:
            try:
                rows = read_still()
                status = "received"
            except (EOFError, ValueError, TimeoutError, ConnectionError, OSError, RuntimeError) as e:
                status = repr(e)
        images, ts = cameras.bundle()
        stamp = NOW()
        qs = stationary_exposure(rows, ts)
        stats = dict(
            timestamp=time.time(),
            views=list(images),
            rates=speeds,
            errors=cameras.errors,
            brightness={
                k: int(np.median(cv.cvtColor(im[::8, ::8], cv.COLOR_RGB2GRAY)))
                for k, im in images.items()
            },
            profile={k: f.profile for k, f in cameras.feeds.items()},
            age_ms={k: round(1000 * (stamp - t), 1) for k, t in ts.items()},
            skew_ms=round(1000 * (max(ts.values()) - min(ts.values())), 2) if ts else None,
            telemetry=status,
            q_image=qs,
            mode=rows[-1]["mode"] if rows else None,
            q=rows[-1]["q"] if rows else None,
            normal=rows[-1]["normal"] if rows else None,
            running=rows[-1]["running"] if rows else None,
            offset=rows[-1]["offset"] if rows else None,
            max_dq=max(max(abs(r["v"])) for r in rows) if rows else None,
        )
    for k, im in images.items():
        cv.imwrite(str(dst / (k + ".png")), im[:, :, ::-1])
    if images:
        cells = []
        for k in ("wrist", "shoulder_down", "left", "right"):
            img = np.zeros((270, 480, 3), np.uint8)
            if k in images:
                a = images[k]
                w = int(a.shape[1] * 270 / a.shape[0])
                img[:, (480 - w) // 2 : (480 - w) // 2 + w] = cv.resize(
                    a[:, :, ::-1], (w, 270), interpolation=cv.INTER_AREA
                )
            cells.append(img)
        cv.imwrite(str(dst / "contact.jpg"), np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]))
    src = json.dumps(stats, default=lambda v: v.tolist(), ensure_ascii=False)
    (dst / "frame.json").write_text(src)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--telemetry", action="store_true")
    ap.add_argument("--seconds", type=float, default=1.0)
    args = ap.parse_args()
    snapshot(args.out, args.telemetry, args.seconds)
    print((args.out / "frame.json").read_text())
