"""Offline regression tests. No connection to a controller or a camera."""

from io import BytesIO
import re
import struct
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
from sorbonne_control import readout as io
from sorbonne_control.jaw_feedback import idle, message, PROGRAM
from sorbonne_control.shadow import Live
from sorbonne_control.station import Station


def packet(op, body):
    return io.HEADER.pack(3 + len(body), op) + body


class Observation(unittest.TestCase):
    def test_only_outputs(self):
        sock = Mock()
        data = io.STATE.pack(1, 1.25, *([0.0] * 24), 7, 1, 1)
        stream = BytesIO(
            packet(b"V", b"\1")
            + packet(b"v", struct.pack(">4I", 5, 22, 2, 0))
            + packet(b"O", b"\1" + io.TYPES)
            + packet(b"S", b"\1")
            + packet(b"U", data)
        )
        m = io.Reader(sock, stream).read()
        self.assertTrue(m["normal"])
        self.assertFalse(m["running"])
        self.assertEqual(
            [x.args[0][2:3] for x in sock.sendall.call_args_list],
            [b"V", b"v", b"O", b"S"],
        )
        for op in [b"I", b"U", b"P"]:
            with self.assertRaises(ValueError):
                io.request(sock, stream, op)
        self.assertEqual(sock.sendall.call_count, 4)
        with self.assertRaises(EOFError):
            io.packet(BytesIO(b"\0"))

    def test_primary_and_grip(self):
        sock = Mock()
        self.assertEqual(
            io.read_jaw(sock, BytesIO(b"POS 3\nFLT 0\n")), dict(POS=3, FLT=0)
        )
        self.assertEqual(
            [c.args[0] for c in sock.sendall.call_args_list],
            [b"GET POS\n", b"GET FLT\n"],
        )
        calls = set(re.findall(rb"\b(\w+)\(", PROGRAM))
        self.assertEqual(
            calls,
            {
                b"sorbonne_feedback",
                b"socket_open",
                b"socket_close",
                b"socket_get_var",
                b"textmsg",
                b"sleep",
            },
        )
        self.assertEqual(
            re.findall(rb'socket_get_var\("(\w+)"', PROGRAM), [b"POS", b"FLT"]
        )
        raw = b"\0" * 10 + b"SORB_POS=3"
        self.assertEqual(
            message(BytesIO(struct.pack(">IB", len(raw) + 5, 20) + raw)), "SORB_POS=3"
        )

    def test_idle_only(self):
        r = dict(normal=True, running=False, v=np.zeros(6), received_s=time.monotonic())
        rows = [dict(**r, controller_s=i / 500) for i in range(100)]
        idle(rows)
        for change in (
            dict(normal=False),
            dict(running=True),
            dict(v=np.ones(6)),
            dict(received_s=0.0),
        ):
            with self.assertRaises(RuntimeError):
                idle(rows[:-1] + [{**rows[-1], **change}])

    def test_time_and_width(self):
        t = time.monotonic()
        live = Live()
        s = live.station
        self.assertIsNone(s.executor)
        rgb = np.zeros((4, 4, 3), np.uint8)

        def feed(dt):
            s.telemetry(t + dt, dict(q=np.ones(6) * dt, v=np.ones(6), normal=True))

        feed(-0.12)
        feed(-0.08)
        self.assertFalse(s.image(rgb, t, exposure=t - 0.1, max_bracket=0.008))
        feed(-0.078)
        feed(-0.001)
        self.assertTrue(s.image(rgb, t, exposure=t - 0.079, max_bracket=0.008))
        with self.assertRaises(RuntimeError):
            s.observe(t)
        np.testing.assert_allclose(
            s.observe(t, allow_missing_width=True)["q_image"], -0.079, atol=1e-8
        )
        with patch.object(live, "update"):
            live._record(dict(POS=3, FLT=0))
            self.assertAlmostEqual(
                live.observe()["gripper_width"], 0.141173066, places=7
            )
            live.jaw_time -= 0.30
            self.assertIsNone(live.observe()["gripper_width"])
            live.controller_feedback = True
            with self.assertRaises(RuntimeError):
                live.observe()
        with self.assertRaises(RuntimeError):
            s.gripper(dict(POS=3, FLT=8))
        with self.assertRaises(RuntimeError):
            Station().step(np.zeros(6), 0.14)


if __name__ == "__main__":
    unittest.main()
