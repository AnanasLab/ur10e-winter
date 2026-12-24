"""Offline replay of the archived pickup and failed descent, 20261215-232220-play-57125.

Pass the log directory. The old recording contains no paused close-up.
Use two video frames near each upper waypoint with the nearest RTDE sample.
Non-target obstacles use the bounding boxes stored by the original tracker.
"""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arm
import station
from geometry import rect, wrap
from packing import Drop, Grip
from perception import Gift, Goal
from plan import transfer
from sorbonne.model import fk, last, gap
from stand.schedule import check_edge
from stand.wrist import inspect as verify_pick
from world import World


class ReplayActor(station.Actor):
    """Use production motion checks only. No driver or camera connection."""

    def __init__(self, planner, q, stopped):
        self.arm = planner.arm
        self.q = q.copy()
        self.stopped = stopped
        self.tcps = 0.22
        self.gaps = np.array([gap(last(fk(arm.HOME, float(i)))) for i in range(256)])
        self.log = lambda *args, **kw: None

    def position(self):
        return self.q

    def fingers(self, g, q, target, **kwargs):
        return dict(POS=target)

    def perform(self, block):
        assert block["phase"] == "pregrasp" and block["stops"][-1][1].phase == "above"
        self.q = self.stopped
        return self.q

    def go_back(self, *args):
        raise AssertionError("Unexpected rejection")


def images_at(folder, t):
    with (folder / "video/wrist.csv").open() as f:
        rows = list(csv.DictReader(f))
    frame = min((int(r["frame"]) for r in rows if r["exposure_s"]),
                key=lambda i: abs(float(rows[i]["exposure_s"]) - t))
    cap = cv.VideoCapture(str(folder / "video/wrist.mp4"))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, frame)
        return [cap.read()[1][:, :, ::-1].copy() for _ in range(2)]
    finally:
        cap.release()


def replay(folder, number, t, blank=False):
    events = [json.loads(line) for line in (folder / "journal.jsonl").read_text().splitlines()]
    source = next(e for e in events if e["event"] == "plan" and e["move"] == number)
    view = [e for e in events if e["event"] == "view"][number-1]
    near = min((e for e in events if e["event"] == "telemetry"), key=lambda e: abs(e["s"] - t))
    q = np.array(near["q"])
    before = np.array(json.loads((folder / f"view-{number:03d}/frame.json").read_text())["q"])
    world = World()
    world.goal = Goal("ring", np.array(view["centre"]))
    for track in view["tracks"]:
        r = SimpleNamespace(**track)
        world.objects.append(Gift(np.array(r.xy), rect(r.xy, r.size, r.yaw), r.height, r.yaw,
                                  np.array(r.size), r.kind, 0.6, r.views, r.uid, r.z))
    obj = next(o for o in world.objects if o.uid == source["uid"])
    grip = Grip(source["grip"], source["aperture"], np.array(source["shift"]), 1,
                extra=source["requested_open"]-source["aperture"], height=source["contact_height"])
    drop = Drop(np.array(source["dest"]), source["angle"], source["z"])
    planner = station.Planner()
    planner.arm.guard.stand_margin = 0.003
    try:
        actor = ReplayActor(planner, before, q)
        pilot = SimpleNamespace(planner=planner, world=world)
        others = [o for o in world.objects if o.uid != obj.uid]
        angle = arm.axis_angle(before)
        flipped = round((arm.axis_angle(q) - angle - wrap(grip.yaw - angle)) / np.pi)
        original, why = transfer(planner.arm, before, 0.085, obj, grip, drop, world.goal, others, flipped=flipped)
        assert original, why
        state = dict(POS=actor.register(0.085))
        ready, why = actor.prepare(original, before, state, world.goal, others)
        assert ready, why
        images = images_at(folder, t)
        if blank:
            images = [np.zeros_like(im) for im in images]
        with tempfile.TemporaryDirectory() as tmp, patch("stand.wrist.capture", return_value=(images, [t, t+1/15])):
            job = station.Session(Path(tmp)/"test")
            new, run, _, _, _ = verify_pick(job, 1, pilot, actor, None, original, ready, before,
                                          state, 420, clock=lambda: t)
        assert new.grip is grip and new.drop is drop
        if blank:
            assert new.obj is obj
        for label, block in (("original", ready[0][0]), ("updated", run[0][0])):
            fetch = [s for _, s in block["stops"]]
            why = check_edge(planner.arm, world.goal, block["q"][0], actor.width(ready[1]), fetch, [new.obj])
            print(number, label, why or "clear")
            assert bool(why) == (number == 2 and label == "original")
    finally:
        planner.close()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    replay(path, 1, 12.6186)
    replay(path, 2, 36.8183)
    replay(path, 1, 12.6186, blank=True)
