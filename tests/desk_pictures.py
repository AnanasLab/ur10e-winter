"""Image-only team view. No hardware connections."""
from http.cookiejar import CookieJar
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPCookieProcessor, Request

import cv2
import numpy as np
from backends.real import Observer
from service.desk.lan import interface, TeamHTTPS
from service.desk.pictures import Pictures
from service.desk.server import server
from service.desk.state import Desk, VIEWS


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


class TeamPictures(unittest.TestCase):
    def test_orientation_and_millimetres(self):
        src = Observer()
        self.addCleanup(src.close)
        cache = Pictures()
        # A non-symmetric grid makes both a missing and a double rotation visible.
        rgb = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
        depth = np.array([[0, .39, 1.002], [1.73, 2.113, .008]], np.float32)
        for i, key in enumerate(("right", "left", "wrist", "shoulder_down", "shoulder_up")):
            src.calibration[key] = {"size": [3, 2]}
            want = rgb[::-1, ::-1] if i < 2 else rgb
            src.image(i, key, src.clock(), rgb, depth if i < 4 else None)
            row = src.latest()[key]
            np.testing.assert_array_equal(row["rgb"], want)
            self.assertFalse(row["rgb"].flags.writeable)
            cache.publish(key, row)
            np.testing.assert_array_equal(decode(cache.read(key, "rgb"))[:, :, ::-1], want)
            if i < 4:
                metric = depth[::-1, ::-1] if i < 2 else depth
                self.assertFalse(row["depth"].flags.writeable)
                np.testing.assert_array_equal(row["depth"], metric)
                mm = decode(cache.read(key, "depth"))
                self.assertEqual(mm.dtype, np.uint16)
                np.testing.assert_array_equal(mm, np.rint(metric * 1000))
            else:
                self.assertIsNone(cache.read(key, "depth"))
            # The bundled V4L2 source has already corrected the orientation.
            src.image(i, key, src.clock(), want, upright=True)
            np.testing.assert_array_equal(src.latest()[key]["rgb"], want)

    def test_cache(self):
        cache = Pictures()
        depth = np.array([[np.inf, np.nan, -1, 0, .1236]], np.float32)
        for i in range(6):
            cache.publish("wrist", dict(seq=i, rgb=np.full((1,5,3), i, np.uint8), depth=depth))
            if i == 0:
                first = cache.links()["wrist"]
        self.assertIsNone(cache.read("wrist", "rgb", first))
        self.assertEqual(len(cache.cache["wrist"]), 3)
        np.testing.assert_array_equal(decode(cache.read("wrist", "depth")), [[0,0,0,0,124]])

    def test_team_only_reads_images(self):
        with tempfile.TemporaryDirectory() as folder:
            desk = Desk(Path(folder), "stand")
            self.addCleanup(desk.db.close)
            code = desk.action("admin", dict(op="team", name="Test", rev=desk.s["rev"]))["code"]
            pictures = Pictures()
            for k in VIEWS:
                pictures.publish(k, dict(seq=1, rgb=np.zeros((4,4,3),np.uint8),
                                         depth=np.ones((4,4),np.float32)))
            # HTTP must work with no device, telemetry or controller methods.
            desk.devices = SimpleNamespace(pictures=pictures)
            with server(desk, 0, "", False) as host:
                thread = threading.Thread(target=host.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{host.server_port}/"
                    client = build_opener(HTTPCookieProcessor(CookieJar()))
                    client.open(Request(base+"team/login", json.dumps(dict(code=code)).encode(),
                                        {"X-Desk":"1"})).close()
                    state = json.load(client.open(base+"team/state"))
                    self.assertEqual(state["feed"], pictures.links())
                    for path in ["team/telemetry", "admin/", "team/frame?cam=shoulder_up&depth=1"]:
                        with self.assertRaises(HTTPError) as err:
                            client.open(base+path)
                        self.assertIn(err.exception.code, (400,404))
                    for key in VIEWS:
                        link = base+"team/frame?cam="+key+"&pic="+state["feed"][key]
                        self.assertEqual(client.open(link+"&raw=1").read(), pictures.read(key,"rgb"))
                        if key != "shoulder_up":
                            mm = decode(client.open(link+"&depth=1").read())
                            self.assertTrue(np.all(mm == 1000))
                    self.assertFalse(desk.s["runs"])
                finally:
                    host.shutdown()
                    thread.join()

    def test_local_network(self):
        lan = interface("10.64.10.5/19")
        stub = SimpleNamespace(network=lan.network)
        self.assertTrue(TeamHTTPS.verify_request(stub, None, ("10.64.12.1",1)))
        self.assertFalse(TeamHTTPS.verify_request(stub, None, ("10.90.0.7",1)))
        for invalid in ("0.0.0.0/0","10.64.10.5","127.0.0.1/8","10.0.0.1/8"):
            with self.assertRaises(ValueError):
                interface(invalid)


if __name__ == "__main__":
    unittest.main()
