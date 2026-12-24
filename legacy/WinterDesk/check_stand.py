"""Integration with genuine Winter Proxy, Project and Archive. Synthetic sensors only.
No physical drivers are constructed. No motion requests or hardware connections."""

import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backends.stand.servo import register
from rig import profile
from runtime.archive import Archive
from runtime.history import History
from sorbonne_control.control import HOME

from desk import VIEWS, Desk, Problem
from projects import CAMS, pack
from runner import Devices, review


class FixedArm:
    def __init__(self, src, cameras):
        self.observer = src
        self.pos = register(0.0)
        self.contact = False

    def stationary(self):
        self.watch()
        return HOME[:6].copy()

    def check(self):
        return self.observer.latest()

    def connect(self, *args):
        raise AssertionError("no movement expected")


def feed(src, quit_event):
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    q = HOME[:6].copy()
    while not quit_event.is_set():
        t = time.monotonic()
        src.push(
            "state", t, normal=True, q=q, v=q * 0, safety_bits=1, controller_s=t - 100
        )
        for k in VIEWS:
            src.push(k, t, rgb=rgb, T_base_camera=np.eye(4), q_image=q)
        quit_event.wait(0.025)


def test(data, winter):
    d = Desk(data, "stand", winter)

    def admin(op, **fields):
        return d.action("admin", dict(op=op, rev=d.s["rev"], **fields))

    user = "Fixture"
    admin("team", name=user)
    admin(
        "settings",
        **dict(d.s["settings"], phase="both", practice=1, ranked=1, publish=True),
    )
    proj = data / "source"
    proj.mkdir()
    (proj / "agent.py").write_text(
        "def run(env):\n    import time\n    env.reset()\n    time.sleep(.28)\n"
    )
    pack(proj, data / "input.zip", "tree", user, "agent.py:run", "gym", CAMS)
    d.action(user, dict(op="add", task="tree"), (data / "input.zip").read_bytes())
    i = d.action(user, dict(op="join", mode="ranked", pid=1))["id"]
    admin("pick", id=i)
    src = History()
    src.calibration = profile()
    src.calibration.setdefault("shoulder_up", {})
    with (
        Archive(data / "session.sqlite", src.calibration) as src_archive,
        patch("backends.stand.hardware.Hardware", FixedArm),
    ):
        src.archive = src_archive
        done = threading.Event()
        th = threading.Thread(target=feed, args=(src, done), daemon=True)
        th.start()
        d.devices = Devices(src)
        try:
            time.sleep(0.25)
            p = d.s["projects"][0]
            args = dict(id=i, digest=p["digest"], scene=True, clear=True)
            try:
                admin("start", confirm="wrong", **args)
            except Problem as ex:
                assert "совпало" in str(ex)
            else:
                raise AssertionError("missing confirmation")
            admin("start", confirm="UR10e " + p["digest"][:12], **args)
            while d.signals:
                time.sleep(0.05)
            r = d.s["runs"][0]
            print(r, flush=True)
            assert r["status"] == "review" and "error" not in r
            admin("score", id=i, count=3)
            assert d.view(user)["board"][0]["total"] == 3
        finally:
            done.set()
            th.join()
            src.close()
    for _ in range(40):
        info = review(d, r)
        if info["status"] == "complete":
            break
        time.sleep(0.5)
    print(info["status"], list(info["cameras"]), flush=True)
    assert info["status"] == "complete" and len(info["cameras"]) == 5


if __name__ == "__main__":
    test(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
