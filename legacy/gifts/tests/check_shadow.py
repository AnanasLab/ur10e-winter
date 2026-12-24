"""Recompute exposures, measured opening and proposed actions without a robot."""

import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from sorbonne_control.station import hermite, Station, DELAYS
from sorbonne_control.participant import Participant


def audit(folder):
    def records(name):
        return [
            json.loads(s) for s in (folder / (name + ".jsonl")).read_text().splitlines()
        ]

    trial = json.loads((folder / "result.json").read_text())
    assert trial["error"] is None
    samples = records("rtde")
    decisions = records("decisions")
    grip = json.loads((folder / "captures.json").read_text())["grip"]
    ts = np.array([r["received_s"] for r in samples])
    assert np.all(np.diff(ts) > 0)
    assert all(r["normal"] for r in samples)
    assert not samples[-1]["running"]
    assert trial["full_peak_abs_dq"] == 0
    assert len(decisions) == trial["policy_calls"]["count"] > 0
    camera = trial["camera"]
    seen = set()
    jaw = Station()
    max_delta, max_bracket, max_age = 0.0, 0.0, 0.0

    def knot(i):
        return ts[i], np.array(samples[i]["q"]), np.array(samples[i]["v"])

    with Participant("examples/transfer.py") as worker:
        for record in decisions:
            obs = record["obs"]
            t = record["exposure_s"]
            check = record["observation_s"]
            assert abs(record["receipt_s"] - t - DELAYS[camera]) < 1e-8
            assert abs(check - t - obs["image_age"]) < 1e-8
            j = ts.searchsorted(t)
            assert 0 < j < len(ts)
            max_bracket = max(max_bracket, ts[j] - ts[j - 1])
            assert max_bracket <= 0.008
            estimate = hermite(knot(j - 1), knot(j), t)
            max_delta = max(max_delta, max(abs(estimate - obs["q_image"])))
            assert max_delta < 1e-9
            actual = samples[ts.searchsorted(record["arm_s"])]
            assert (
                record["arm_s"] == actual["received_s"] <= check
                and actual["q"] == obs["q"]
                and actual["v"] == obs["dq"]
            )
            if grip:
                stamp, pos, fault = next(m for m in reversed(grip) if m[0] <= check)
                max_age = max(max_age, check - stamp)
                assert max_age <= 0.25
                jaw.gripper(dict(POS=pos, FLT=fault))
                assert abs(obs["gripper_width"] - jaw.width) < 1e-9
            else:
                assert obs["gripper_width"] is None
            name = obs["image"]
            seen.add(name)
            image = cv.imread(str(folder / name))
            assert image is not None and image.std() > 1
            if camera == "wrist":
                assert image.shape == (720, 1280, 3)
            obs["image"] = image[:, :, ::-1].copy()
            action, _ = worker.decide(obs, 1.0)
            np.testing.assert_allclose(
                action["q_target"], record["proposal"]["q_target"], rtol=0, atol=1e-9
            )
            assert action["gripper_width"] == record["proposal"]["gripper_width"]
    assert len(seen) == trial["unique_images"]
    metrics = dict(
        verified_decisions=len(decisions),
        verified_images=len(seen),
        max_q_image_error_rad=float(max_delta),
        max_bracket_ms=round(max_bracket * 1000, 3),
        max_jaw_sample_age_ms=round(max_age * 1000, 3) if grip else None,
    )
    print(folder, metrics)
    (folder / "audit.json").write_text(
        json.dumps(dict(**trial, verification=metrics), indent=2)
    )


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        audit(Path(directory))
