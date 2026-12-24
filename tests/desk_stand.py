"""Integration with genuine Winter Proxy, Project and Archive. Synthetic sensors only.
No physical drivers are constructed. No motion requests or hardware connections."""

import json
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
from service.desk.runner import Devices, review
from service.desk.state import VIEWS, Desk, Problem
from service.projects import CAMS, pack
from sorbonne_control.control import HOME


class FixedArm:
    def __init__(self, src, cameras):
        self.observer = src
        self.pos = register(0.0)
        self.contact = False

    def stationary(self):
        assert self.resume_idle is True
        self.watch()
        return HOME[:6].copy()

    def check(self):
        return self.observer.latest()

    def connect(self, *args):
        raise AssertionError("no movement expected")


def feed(src, quit_event):
    samples = {}
    for k in VIEWS:
        w, h = profile()[k]["size"] if k in CAMS else (160, 120)
        samples[k] = dict(rgb=np.zeros((h,w,3), np.uint8))
        if k in CAMS:
            samples[k]["depth"] = np.ones((h,w), np.float32)
    q = HOME[:6].copy()
    while not quit_event.is_set():
        t = time.monotonic()
        src.push(
            "state", t, normal=True, q=q, v=q * 0, safety_bits=1, controller_s=t - 100
        )
        for k in VIEWS:
            src.push(k, t, **samples[k], T_base_camera=np.eye(4), q_image=q)
        quit_event.wait(0.025)


def test(data, transfer=False):
    d = Desk(data, "sim" if transfer else "stand")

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
    if transfer:
        source = d.action(user, dict(op="join", mode="sim", pid=1, seed=6))["id"]
        while d.signals:
            time.sleep(0.1)
        original = d.s["runs"][source - 1]
        assert original["status"] == "done", original
        digest = d.s["projects"][0]["digest"]
        i = admin("join", mode="ranked", pid=1, sourceSim=source, digest=digest)["id"]
        d.db.close()
        d = Desk(data, "stand")
        assert d.s["queue"] == [i] and not d.signals
    else:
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
            with patch.object(d.devices, "info", return_value={"ready": True, "home": False}):
                try:
                    admin("start", confirm="UR10e " + p["digest"][:12], resumeIdle=True, **args)
                except Problem as ex:
                    assert "HOME" in str(ex)
                else:
                    raise AssertionError("recovery outside HOME")
            admin("start", confirm="UR10e " + p["digest"][:12], resumeIdle=True, **args)
            while d.signals:
                time.sleep(0.05)
            r = d.s["runs"][i - 1]
            print(r, flush=True)
            assert r["status"] == "review" and "error" not in r
            admin("score", id=i, count=3)
            assert d.view(user)["board"][0]["total"] == 3
        finally:
            done.set()
            th.join()
            src.close()
    if transfer:
        assert r["sourceSim"] == source and r["requestedBy"] == "admin"
        for attempt in (source, i):
            report = json.loads((data / str(attempt) / "summary.json").read_text())
            assert report["sha256"] == digest
        assert list(data.glob(digest + ".zip")) and len(d.s["projects"]) == 1
        d.db.close()
        d = Desk(data, "sim")
        assert d.view(user)["board"][0]["total"] == 3
        print("Shared ZIP verified", digest, flush=True)
    for _ in range(40):
        info = review(d, r)
        if info["status"] == "complete":
            break
        time.sleep(0.5)
    print(info["status"], list(info["cameras"]), flush=True)
    assert info["status"] == "complete" and len(info["cameras"]) == 5


if __name__ == "__main__":
    test(Path(sys.argv[1]).resolve(), "--from-sim" in sys.argv[2:])
