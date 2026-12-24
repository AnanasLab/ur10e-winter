"""Single-owner RealSense RGB-D feeds with depth aligned to color."""
import socket, struct, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

SDK = Path("/home/robot/.local/share/sorbonne-align/sdk")
PROFILES = {
    "wrist": (1280, 720, 5, 1280, 720, 5),
    "shoulder_down": (1920, 1080, 15, 1280, 720, 15),
    "left": (1280, 800, 15, 1280, 720, 15),
    "right": (1280, 800, 15, 1280, 720, 15),
}

# RealSense alignment can hold the Python GIL longer than a servo tick.
# Run each SDK pipeline in its own interpreter. Only metadata and raw arrays
# cross the local socket, never driver handles or executable objects.
_HEADER = struct.Struct("!dI")


def _write_frame(sock, stamp, rgb, depth):
    sock.sendall(_HEADER.pack(stamp, 0))
    sock.sendall(memoryview(rgb).cast("B"))
    sock.sendall(memoryview(depth).cast("B"))


def _capture(sock, key, serial):
    if SDK.is_dir() and str(SDK) not in sys.path:
        sys.path.insert(0, str(SDK))
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    w, h, fps, dw, dh, dfps = PROFILES[key]
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    cfg.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, dfps)
    prof = pipe.start(cfg)
    try:
        align = rs.align(rs.stream.color)
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        while True:
            frames = align.process(pipe.wait_for_frames())
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                continue
            rgb = np.ascontiguousarray(np.asarray(color.get_data())[:, :, ::-1])
            metric = np.ascontiguousarray(np.asarray(depth.get_data(), dtype=np.float32) * scale)
            if rgb.shape != (h, w, 3) or rgb.dtype != np.uint8 or metric.shape != (h, w) or metric.dtype != np.float32:
                raise ValueError("Unexpected RGB-D layout")
            # Preserve the SDK delivery time, including any subsequent IPC
            # delay in the age reported to the observer.
            _write_frame(sock, time.monotonic(), rgb, metric)
    finally:
        pipe.stop()


def _read_frame(stream, width, height):
    header = stream.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise EOFError("Camera worker disconnected")
    stamp, error_size = _HEADER.unpack(header)
    if error_size:
        raise RuntimeError(stream.read(min(error_size, 1024)).decode("utf-8", "replace"))
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    depth = np.empty((height, width), dtype=np.float32)
    for arr in (rgb, depth):
        if stream.readinto(memoryview(arr).cast("B")) != arr.nbytes:
            raise EOFError("Incomplete RGB-D frame")
    return stamp, rgb, depth


class Feed:
    def __init__(self, key, serial, sink):
        self.key, self.serial, self.sink = key, str(serial), sink
        self.stop = threading.Event()
        self.error = self.profile = None
        self.sock, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), key, self.serial, str(child.fileno())],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
            )
        except BaseException:
            self.sock.close()
            raise
        finally:
            child.close()
        self.thread = threading.Thread(target=self.run, name="realsense-" + key, daemon=True)
        self.thread.start()

    def run(self):
        profile = PROFILES[self.key]
        try:
            with self.sock.makefile("rb") as stream:
                while not self.stop.is_set():
                    frame = _read_frame(stream, *profile[:2])
                    if self.stop.is_set():
                        break
                    self.profile = profile
                    self.sink.push(*frame)
        except Exception as exc:
            if not self.stop.is_set():
                self.error = str(exc)
        finally:
            self.sock.close()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()

    def close(self):
        self.stop.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.thread.join(6)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[3])) as channel:
        try:
            _capture(channel, sys.argv[1], sys.argv[2])
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            msg = str(exc).encode("utf-8", "replace")[:1024] or b"Camera failed"
            try:
                channel.sendall(_HEADER.pack(0, len(msg)) + msg)
            except OSError:
                pass
