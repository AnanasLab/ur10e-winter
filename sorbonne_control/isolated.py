"""Linux evaluation. Private PID, network and mount namespaces, no server tree.
Only a bounded JSON response is accepted from the policy.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, sys, subprocess, signal, json, time
import threading
import numpy as np
from .control import target


class Isolated:
    def __init__(self, path, allow_finish=True, startup=30, project=None, *, log_path=None):
        packages = Path(np.__file__).parent.parent
        cmd = [
            "/usr/bin/bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--symlink",
            "usr/bin",
            "/bin",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--size",
            "67108864",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/tmp",
            "--ro-bind",
            str(Path(path).resolve()),
            "/policy.py",
            "--ro-bind",
            str(Path(__file__).with_name("policy_io.py")),
            "/driver.py",
        ]
        if project is not None:
            cmd[-4]='/project'
            cmd[-2]=str(Path(__file__).resolve().parents[1]/'service/entry.py')
            cmd.extend(project)
        for name in (
            "numpy",
            "numpy.libs",
            "scipy",
            "scipy.libs",
            "cv2",
            "opencv_python_headless.libs",
            "PIL",
            "pillow.libs",
        ):
            if (packages / name).exists():
                cmd.extend(["--ro-bind", str(packages / name), "/packages/" + name])
        cmd += ["--remount-ro", "/", "--", "/usr/bin/python3", "-ISB", "/driver.py"]
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if log_path is not None else subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin"},
        )
        self._log_thread = None
        if log_path is not None:
            self._log_thread = threading.Thread(target=self._capture, args=(log_path,), daemon=True)
            self._log_thread.start()
        self.pool = ThreadPoolExecutor(1)
        try:
            if self.pool.submit(self.read).result(startup) != {"ready": True}:
                raise RuntimeError("Invalid initialization")
        except BaseException:
            self.close()
            raise

    def _capture(self, path):
        # Keep draining after the cap, even if the output file cannot be written.
        with self.p.stderr as stream:
            try:
                with path.open("xb", buffering=0) as out:
                    left = 1 << 20
                    while left and (chunk := stream.read1(8192)):
                        left -= out.write(chunk[:left])
            except OSError:
                pass
            while stream.read1(8192):
                pass

    def read(self):
        line = self.p.stdout.readline(4097)
        if not line or len(line) > 4096:
            raise ValueError("Policy stopped or oversized response")
        data = json.loads(line)
        if not isinstance(data, dict) or "error" in data:
            raise ValueError(str(data)[:400])
        return data

    def infer(self, obs):
        f = self.p.stdin
        public = {k: v for k, v in obs.items() if k not in ("image", "images", "depth")}
        public["sizes"] = {k: list(v.shape) for k, v in obs["images"].items()}
        # Depth frames can contain millions of float32 samples. Keep them out
        # of the JSON header and in the same order as their shape descriptors.
        depth = obs.get("depth", {})
        if "depth" in obs:
            public["depth_sizes"] = {k: list(v.shape) for k, v in depth.items()}
        f.write(
            json.dumps(public, default=lambda a: a.tolist(), allow_nan=False).encode()
            + b"\n"
        )
        for a in obs["images"].values():
            f.write(memoryview(np.ascontiguousarray(a)).cast("B"))
        for a in depth.values():
            f.write(memoryview(np.ascontiguousarray(a, dtype=np.float32)).cast("B"))
        f.flush()
        reply = self.read()
        if set(reply) == {"finish"} and reply["finish"] is True:
            return reply
        if set(reply) != {"q_target", "gripper_width"}:
            raise ValueError("Invalid action")
        target(reply["q_target"], reply["gripper_width"])
        if not np.isfinite(reply["q_target"]).all():
            raise ValueError("Non-finite command")
        return reply

    def decide(self, obs, timeout):
        start = time.monotonic()
        a = self.pool.submit(self.infer, obs).result(timeout)
        elapsed = time.monotonic() - start
        if elapsed > timeout:
            raise TimeoutError
        return a, elapsed

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait()
        self.pool.shutdown()
        self.p.stdin.close()
        self.p.stdout.close()
        if self._log_thread is not None:
            self._log_thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
