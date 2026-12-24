"""Record the existing BGR camera buffers without blocking camera or control threads."""
import csv
import subprocess
import threading
import time
import cv2 as cv
import numpy as np
from sorbonne_control.station import DELAYS

FPS = 15


class Recording:
    def __init__(self, job, rig):
        self.job = job
        self.path = job.path / "video"
        self.inputs = {**rig.pending, **rig.rings}
        self.flip = {k for k in self.inputs if rig.feeds[k].i in (0, 1)}
        self.stop = threading.Event()
        self.processes = {}
        self.threads = []
        self.stats = {}

    def __enter__(self):
        self.path.mkdir()
        try:
            for k, buf in self.inputs.items():
                w, h = buf.size
                # Independent process group: Ctrl+C closes stdin via __exit__
                # and allows the encoder to finish its last MP4 fragment.
                with (self.path / (k + ".log")).open("wb") as err:
                    self.processes[k] = subprocess.Popen([
                        "ffmpeg", "-nostdin", "-loglevel", "error", "-n",
                        "-f", "rawvideo", "-pixel_format", "bgr24",
                        "-video_size", f"{w}x{h}", "-framerate", str(FPS), "-i", "-",
                        "-an", "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
                        "-tune", "zerolatency", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-g", str(FPS), "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                        str(self.path / (k + ".mp4")),
                    ], stdin=subprocess.PIPE, stderr=err, start_new_session=True)
            self.start = time.monotonic()
            self.end = None
            for k in self.inputs:
                thread = threading.Thread(target=self.write, args=(k,), daemon=True)
                thread.start()
                self.threads.append(thread)
            self.job.log("recording", path=str(self.path), cameras=list(self.inputs),
                         fps=FPS, start_s=self.start - self.job.t0)
            return self
        except BaseException:
            self.__exit__()
            raise

    def write(self, k):
        stats = self.stats[k] = dict(frames=0, missing=0, repeated=0)
        buf = self.inputs[k]
        previous = None
        delay = DELAYS[k]
        try:
            with self.processes[k].stdin as pipe, (self.path / (k + ".csv")).open("w") as log:
                rows = csv.writer(log)
                rows.writerow(["frame", "session_s", "exposure_s", "status"])
                while True:
                    i = stats["frames"]
                    target = self.start + i / FPS
                    self.stop.wait(max(0, target + delay + 0.045 - time.monotonic()))
                    if self.end is not None and target >= self.end:
                        break
                    samples = buf.samples.copy()
                    best = min(samples, key=lambda a: abs(a[0] - delay - target), default=None)
                    if best is None or abs(best[0] - delay - target) > 0.10:
                        frame = np.zeros((buf.size[1], buf.size[0], 3), np.uint8)
                        stamp, status = "", "missing"
                    else:
                        t, frame = best
                        stamp = round(t - delay - self.job.t0, 6)
                        status = "repeated" if previous == t else "ok"
                        previous = t
                        if k in self.flip:
                            frame = cv.flip(frame, -1)
                    pipe.write(memoryview(frame).cast("B"))
                    rows.writerow([i, round(target - self.job.t0, 6), stamp, status])
                    stats["frames"] += 1
                    if status != "ok":
                        stats[status] += 1
        except Exception as exc:
            stats["error"] = str(exc)

    def __exit__(self, *exc):
        self.end = time.monotonic()
        # Let the final exposures reach the existing buffers before closing.
        time.sleep(max(DELAYS.values()) + 0.045)
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=3)
        for k, proc in self.processes.items():
            if k not in self.stats:
                proc.stdin.close()
            try:
                code = proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                code = proc.wait()
            if code:
                self.stats.setdefault(k, {})["error"] = f"ffmpeg {code}"
        for thread in self.threads:
            thread.join(timeout=1)
        self.job.log("recorded", path=str(self.path), streams=self.stats)
