"""Validate observed records of the solver interface and two fully-scored fixtures."""

import sys, json, hashlib
import numpy as np
from pathlib import Path
from sorbonne.model import CAMERAS, RIG
from sorbonne_control.environment import ticks
from sorbonne_control.station import DELAYS
from sorbonne_control.gifts import Gifts
from sorbonne_control.runner import encode, observations
from sorbonne_control.layout import PROFILE


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return list(map(json.loads, p.read_text().splitlines()))


def check_cameras(p, m, steps, primary):
    assert m["version"] == 2 and set(m["cameras"]) == set(CAMERAS)
    assert m["primary_camera"] == m["cameras"][0] == primary
    assert m["camera_delay_ticks"] == ticks(max(DELAYS.values()))
    poses = {a["tick"]: a["q"] for a in rows(p / "steps.jsonl")}
    stamps = set()
    for saved, restored in zip(steps, observations(p), strict=True):
        raw = saved["obs"]
        obs = restored["obs"]
        assert set(raw["images"]) == set(obs["images"]) == set(CAMERAS)
        assert obs["image"] is obs["images"][primary]
        assert raw["image"] == raw["images"][primary]
        age = round(obs["image_age"] * m["hz"])
        stamp = saved["tick"] - age
        assert age >= m["camera_delay_ticks"]
        assert {int(Path(v).stem) for v in raw["images"].values()} == {stamp}
        assert np.isclose(obs["time"] - obs["image_age"], stamp / m["hz"])
        if stamp > 0:
            np.testing.assert_allclose(poses[stamp], obs["q_image"], atol=1e-10)
        hashes = set()
        for name, im in obs["images"].items():
            w, h = RIG[name]["size"]
            assert im.dtype == np.uint8 and im.shape == (h, w, 3)
            assert np.ptp(im[::20, ::20]) > 20
            hashes.add(hashlib.sha256(im).digest())
        assert len(hashes) == 4
        stamps.add(stamp)
    assert len(stamps) > 1
    assert len(list((p / "frames").rglob("*.png"))) == 4 * len(stamps)
    print(p.name, len(stamps), "RGB bundles, 4 cameras, primary", primary)


def check(root):
    assert read(root / "participant/summary.json")["possible"] == 14
    compact = root / "compact"
    meta = read(compact / "manifest.json")
    assert set(meta["cameras"]) == set(CAMERAS) and meta["primary_camera"] == "right"
    assert not meta["frames_saved"] and not (compact / "frames").exists()
    assert read(compact / "result.json")["status"] == "finished"
    compact_rows = list(observations(compact))
    assert len(compact_rows) >= 2
    for row in compact_rows:
        obs = row["obs"]
        assert obs["image"] is None and obs["images"] == {}
        assert obs["q_image"].shape == (6,) and obs["image_age"] > 0
    print("compact", len(compact_rows), "decisions with RGB, no PNG")
    for sub, i in [("participant/1", 0), ("participant/2", 1), ("oval", 0)]:
        p = root / sub
        m = read(p / "manifest.json")
        r = read(p / "result.json")
        t = Gifts(seed=i)
        assert m["profile"] == PROFILE and m["mode"] == t.mode == r["mode"]
        assert m["seed"] == r["seed"] == i and m["catalog"] == list(t.catalog)
        assert m["objects"] == json.loads(encode(t.props()))
        assert m["background"] == "hybrid" and m["camera_profile"]
        assert m["frames_saved"]
        assert r["status"] == "finished" and r["maximum"] == 7
        steps = rows(p / "decisions.jsonl")
        assert steps[-1]["command"] == {"finish": True}
        keys = {
            "q",
            "dq",
            "gripper_width",
            "time",
            "image",
            "images",
            "q_image",
            "image_age",
            "motion_blocked",
        }
        assert all(set(a["obs"]) == keys for a in steps)
        check_cameras(p, m, steps, "shoulder_down" if sub == "oval" else "wrist")
        if sub == "oval":
            assert r["counted"] == ["gift5"] and r["score"] == 1
            assert (p / "transfer.mp4").stat().st_size > 10000
        else:
            assert not r["counted"] and r["score"] == 0
        print(sub, t.mode, r["score"], len(steps), "decisions")
    scores = rows(root / "score.jsonl")
    assert len(scores) == 2 and all(r["score"] == 7 and r["success"] for r in scores)
    assert {r["mode"] for r in scores} == {"tree", "ring"}
    print("seeded interface OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
