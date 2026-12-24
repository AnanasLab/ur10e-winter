"""Camera startup regressions without a driver, hardware or network."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import threading
import numpy as np
from backends.real import Observer

class Feed:
    def __init__(self, alive=True, stuck=False):
        self.thread = SimpleNamespace(is_alive=lambda: self.alive)
        self.stop = threading.Event()
        self.alive, self.stuck = alive, stuck
        self.error = None if alive else "video device unavailable"
        self.frame = None
        self.profile, self.count = None, 0
    def close(self):
        self.stop.set()
        if not self.stuck:
            self.alive = False

class Startup(unittest.TestCase):
    def exercise(self, mode):
        o=Observer()
        specs={"left":(1,(2,2)), "right":(0,(2,2)), "shoulder_up":(4,(2,2))}
        for k in specs:o.calibration[k]=dict(size=[2,2])
        calls=[]; opened=[]
        def resolve(i):
            calls.append(i)
            if i==0 and mode=="missing" and calls.count(i)==1:
                raise RuntimeError("no node")
            if i==0 and mode=="absent":
                raise RuntimeError("not found")
            return "/dev/video"+str(calls.count(i))
        def create(i,size,rate):
            if calls.count(i)>1:
                self.assertTrue(all(f.stop.is_set() for n,f in opened if n==i))
            f=Feed(not(i==0 and mode=="dead" and calls.count(i)==1),i==0 and mode=="stuck")
            opened.append((i,f))
            return f
        def warm(pred, timeout):
            for i,f in opened:
                if i==0 and mode not in ("healthy","fifth"):continue
                if i==4 and mode=="fifth":continue
                f.sink.push(o.clock(), np.zeros((2,2,3),np.uint8))
            return pred()
        with patch.object(o.condition,"wait_for",side_effect=warm):
            o._start_cameras(specs,create,resolve)
        self.assertEqual(calls, [1,0,4]+([] if mode in ("healthy","stuck") else [4 if mode=="fifth" else 0]))
        self.assertFalse(o.feeds["left"].stop.is_set())
        if mode in ("absent","stuck"):
            self.assertIn("right",o.errors)
        else:
            key="shoulder_up" if mode=="fifth" else "right"
            o.feeds[key].sink.push(o.clock(),np.ones((2,2,3),np.uint8))
            self.assertIn(key,o.latest())
            self.assertFalse(o.errors)
            if mode!="healthy":self.assertEqual(o.devices[key],"/dev/video2")
        o.close()
    def test_rgbd_transport(self):
        import socket
        from backends.real.realsense import _write_frame, _read_frame, _HEADER
        rgb = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        depth = np.linspace(0, 3, 20, dtype=np.float32).reshape(4, 5)
        first, second = socket.socketpair()
        with first, second, first.makefile("rb") as stream:
            _write_frame(second, 1.25, rgb, depth)
            _write_frame(second, 1.45, rgb + 1, depth * 2)
            for i, t in enumerate((1.25, 1.45)):
                stamp, color, metric = _read_frame(stream, 5, 4)
                self.assertEqual(stamp, t)
                np.testing.assert_array_equal(color, rgb + i)
                np.testing.assert_array_equal(metric, depth * (i + 1))
            second.sendall(_HEADER.pack(0, 4) + b"test")
            with self.assertRaisesRegex(RuntimeError, "test"):
                _read_frame(stream, 5, 4)
            second.sendall(_HEADER.pack(1.7, 0) + b"partial")
            second.shutdown(socket.SHUT_WR)
            with self.assertRaises(EOFError):
                _read_frame(stream, 5, 4)

    def test_camera_process_exit(self):
        import subprocess
        import sys
        from backends.real import realsense
        original = subprocess.Popen
        # The child uses only the local socket, no camera SDK or USB devices.
        script = ("import socket,sys,struct; s=socket.socket(fileno=int(sys.argv[1])); "
                  "s.sendall(struct.pack('!dI',0,8)+b'no frame'); s.close()")
        def child(args, **kw):
            return original([sys.executable, "-c", script, args[-1]], **kw)
        with patch.object(realsense.subprocess, "Popen", side_effect=child):
            f = realsense.Feed("left", "test", SimpleNamespace())
            self.addCleanup(f.close)
            f.thread.join(4)
            self.assertFalse(f.thread.is_alive())
            self.assertEqual(f.error, "no frame")
            self.assertEqual(f.process.poll(), 0)

    def test_startup(self):
        for mode in ("dead","silent","missing","absent","stuck","healthy","fifth"):
            with self.subTest(mode=mode):self.exercise(mode)

if __name__=="__main__":unittest.main()
