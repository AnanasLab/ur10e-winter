"""Replay the first ball transfer in S24/1 with all four physics steps per tick."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from sorbonne.model import RUBBER_PADS
from sorbonne_control import Env
from sorbonne_control.tasks import make


def replay(env, data):
    task = make("ornaments", 1420, count=10)
    env.reset(data["objects"])
    task.attach(env)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["time_s", "angle_deg", "shift_mm", *sorted(RUBBER_PADS), "other"])
    angles = []
    for tick in range(38 * 125):
        command = data["commands"].get(str(tick))
        if command is not None:
            env.set_target(**command)
        env.advance()
        if env.tick < 3425:  # 27.4 s, immediately before the lift
            continue
        tcp = env.controller.frames["tcp"]
        truth = env.scene.truth
        pose = truth["objects"]["ball6"]["pose"]
        axis = tcp[:3, :3].T @ pose[:3, 2]
        centre = tcp[:3, :3].T @ (pose[:3, 3] - tcp[:3, 3])
        if not angles:
            initial_axis, initial_centre = axis, centre
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(initial_axis, axis)),
                                      initial_axis @ axis))
        shift = np.linalg.norm(centre - initial_centre) * 1000
        if env.tick <= 35 * 125:  # last measurement at the docking target
            angles.append(float(angle))
        loads = dict.fromkeys(sorted(RUBBER_PADS), 0.)
        other = set()
        for c in truth["contacts"]:
            pair = {c["a"], c["b"]}
            if "ball6" not in pair or c["normal_N"] <= 0:
                continue
            peer = (pair - {"ball6"}).pop()
            if peer in loads:
                loads[peer] += c["normal_N"]
            else:
                other.add(peer)
        writer.writerow([env.tick / 125, round(angle, 6), round(shift, 6),
                         *np.round(list(loads.values()), 5), "|".join(sorted(other))])
    result = task.finish(env)
    print(json.dumps(dict(peak_deg=max(angles), dock_deg=angles[-1],
                          counted=result["counted"], events=result["events_500hz"])),
          file=sys.stderr)
    # This is the normal judge after release. No extra angular rule.
    assert "ball6" in result["counted"], result["reasons"].get("ball6")


if __name__ == "__main__":
    fixture = Path(__file__).resolve().parents[1] / "verification/spin/1420.json"
    with Env(engine="isaac", quality="off") as env:
        replay(env, json.loads(fixture.read_text()))
