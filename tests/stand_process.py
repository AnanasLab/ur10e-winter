"""Stand process tests. No arm inputs, live cameras, or network endpoints."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import tempfile
import multiprocessing as mp
import os
from threading import Event, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from backends.stand.hardware import Hardware
from backends.stand.jog.motion import OFFSET
from backends.stand.process import _Feed, _metadata, _pixels, run_stand
from runtime.history import History, encode
from runtime.stand import observation
from sorbonne_control.api import validate_observation, OBSERVATION_FIELDS
from sorbonne_control.control import HOME


class Fixed:
    """Only the observer health checks run on the production adapter."""
    check = Hardware.check
    pos = 3
    contact = False

    def __init__(self, src, cameras):
        self.observer, self.cameras = src, cameras

    def stationary(self):
        self.watch()
        return HOME[:6].copy()

    def connect(self, *args):
        raise AssertionError("Unexpected motion")


class Reader:
    def __init__(self):
        self.pool = ThreadPoolExecutor(1)
        self.p = SimpleNamespace(poll=lambda: None)
        self.seen = Event()
        self.block = Event()
        self.block.set()
        self.ended = False

    def infer(self, obs):
        validate_observation({k: obs[k] for k in OBSERVATION_FIELDS}, ["wrist"])
        assert obs["gripper_width"] == .14
        assert obs["image"] is obs["images"]["wrist"]
        assert obs["image"][0,0,0] == obs["frames"]["wrist"]["seq"] % 255
        assert obs["depth"]["wrist"][0,0] == obs["frames"]["wrist"]["seq"]
        self.seen.set()
        self.block.wait(2)
        return dict(finish=True)

    def terminal(self, obs, transition):
        assert transition[1:3] == (True, False)
        assert obs["depth"]["wrist"][0,0] == obs["frames"]["wrist"]["seq"]
        self.ended = True


def push(src, shape=(720,1280)):
    stamp = time.monotonic()
    seq = src.seq["wrist"] + 1
    src.push("state", stamp, q=HOME[:6], v=np.zeros(6), safety_bits=1,
             normal=True, offset=OFFSET)
    src.push("wrist", stamp, rgb=np.broadcast_to(np.uint8(seq % 255), (*shape, 3)),
             depth=np.broadcast_to(np.float32(seq), shape), q_image=HOME[:6],
             T_base_camera=np.eye(4))


def source():
    src = History()
    src.archive = SimpleNamespace(error=None, closed=False, put=lambda *args: None)
    push(src)
    return src


@contextmanager
def live():
    src = source()
    quit = Event()
    def feed():
        while not quit.wait(.006):
            push(src, (720,1280))
    thread = Thread(target=feed)
    thread.start()
    try:
        yield src
    finally:
        quit.set()
        thread.join()


class Tests(unittest.TestCase):
    def test_exact_rgbd_and_metadata(self):
        src = source()
        start = src.rows["state"][-1]["t"]
        now = start + .012
        def snapshot(rows):
            return observation(rows, ["wrist"], start, now, .09)
        direct = snapshot(src.latest())
        reduced = _metadata(src, ["wrist"])
        self.assertIsNone(reduced["wrist"]["rgb"])
        self.assertIsNone(reduced["wrist"]["depth"])
        packet = snapshot(reduced)
        push(src)
        restored = _pixels(src, packet)
        for key in ("images", "depth"):
            np.testing.assert_array_equal(direct[key]["wrist"], restored[key]["wrist"])
            self.assertFalse(restored[key]["wrist"].flags.writeable)
        def meta(data):
            return encode({k: v for k,v in data.items() if k not in ("images","image","depth")})
        self.assertEqual(meta(direct), meta(restored))
        src.rows["wrist"].popleft()
        with self.assertRaisesRegex(RuntimeError, "Missing exposure"):
            _pixels(src, packet)

    def test_disconnect_and_stale(self):
        for close in (True, False):
            with self.subTest(close=close):
                rx, tx = mp.get_context("spawn").Pipe(False)
                with rx, tx:
                    tx.send((time.monotonic(), _metadata(source(), ["wrist"])))
                    feed = _Feed(rx, None)
                    feed.latest()
                    if close:
                        tx.close()
                        for _ in range(50):
                            if feed.stopped:
                                break
                            time.sleep(.002)
                        self.assertTrue(feed.stopped)
                    else:
                        time.sleep(.05)
                    with self.assertRaisesRegex(RuntimeError, "связь"):
                        feed.latest()

    def test_unavailable_core_stops_before_hardware(self):
        reader = Reader()
        with patch.dict(os.environ, WINTER_SERVO_CPU="999999"), live() as src, reader.pool:
            events = []
            with self.assertRaisesRegex(RuntimeError, "ядро сервоконтура"):
                run_stand(Fixed, src, reader, ["wrist"], "policy", 4.,
                          lambda kind, **kw: events.append(kind))
            self.assertFalse(events)
            self.assertFalse(reader.seen.is_set())

    def test_public_modes(self):
        for mode in ("policy", "gym"):
            with self.subTest(mode=mode), live() as src:
                events = []
                def log(kind, **fields):
                    if kind == "controller" and "WINTER_SERVO_CPU" in os.environ:
                        cpu = int(os.environ["WINTER_SERVO_CPU"])
                        self.assertEqual(fields["cpu"], cpu)
                        self.assertEqual(os.sched_getaffinity(fields["pid"]), {cpu})
                        self.assertNotIn(cpu, os.sched_getaffinity(0))
                    events.append((kind, fields))
                reader = Reader()
                with reader.pool:
                    res = run_stand(Fixed, src, reader, ["wrist"], mode, 4., log)
                self.assertEqual(res["termination"], "finished")
                self.assertTrue(reader.seen.is_set())
                self.assertEqual(reader.ended, mode=="gym")
                self.assertEqual(events[0][0], "controller")
                self.assertNotEqual(events[0][1]["pid"], os.getpid())
                self.assertEqual(events[0][1]["parent"], os.getpid())
                self.assertIsNone(src._video)

    def test_lease_survives_parent_close(self):
        with live() as src, tempfile.NamedTemporaryFile() as temp:
            src.station_lock = open(temp.name, "a")
            self.addCleanup(src.station_lock.close)
            fcntl.flock(src.station_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            def log(kind, **fields):
                if kind == "controller":
                    src.station_lock.close()
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(temp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            reader = Reader()
            with reader.pool:
                run_stand(Fixed, src, reader, ["wrist"], "policy", 4., log)
            self.assertTrue(src.station_lock.closed)
            fcntl.flock(temp, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_reconnect_cannot_resume_attempt(self):
        reader = Reader()
        reader.block.clear()
        with live() as src, reader.pool:
            src.telemetry_epoch = 0
            def reconnect():
                if reader.seen.wait(5):
                    src.telemetry_epoch += 1
            thread = Thread(target=reconnect)
            thread.start()
            try:
                with self.assertRaisesRegex(RuntimeError, "прерывалась|связь|останов"):
                    run_stand(Fixed, src, reader, ["wrist"], "policy", 4.,
                              lambda *a, **k: None)
            finally:
                reader.block.set()
                thread.join()
            self.assertEqual(src.telemetry_epoch, 1)
            self.assertIsNone(src._video)

    def test_stop_does_not_wait_for_pending_policy(self):
        reader = Reader()
        reader.block.clear()
        with live() as src, reader.pool:
            try:
                with self.assertRaisesRegex(RuntimeError, "disconnected|связь|останов"):
                    run_stand(Fixed, src, reader, ["wrist"], "policy", 4.,
                              lambda *a, **k: None, reader.seen)
                self.assertTrue(reader.seen.is_set())
                self.assertIsNone(src._video)
            finally:
                reader.block.set()


if __name__ == "__main__":
    unittest.main(verbosity=2)
