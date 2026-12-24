"""Audit capture poses, decisions and deterministic action replay for a logged episode."""

import json, sys
from pathlib import Path
import numpy as np
from sorbonne_control import Env
from sorbonne_control.runner import observations, replay

folder = Path(sys.argv[1])
meta = json.loads((folder / "manifest.json").read_text())
steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
poses = {s["tick"]: s["q"] for s in steps}
images = set()
for row in observations(folder):
    obs = row["obs"]
    if obs["image"] is not None:
        exposure = row["tick"] - round(obs["image_age"] * 125)
        assert row["tick"] - exposure >= meta["camera_delay_ticks"]
        if exposure > 0:
            np.testing.assert_allclose(poses[exposure], obs["q_image"], atol=1.0e-10)
        images.add(exposure)
    if "accepted" in row:
        assert (
            row["arrival"] == row["accepted"]
            and row["accepted"] >= row["tick"] + 125 * row["elapsed_s"] - 1e-8
        )
print("images", len(images), "ticks", len(steps), flush=True)
with Env(engine=meta["engine"], quality="off") as env:
    error = replay(env, folder)
    print("maximum final pose matrix / joint entry error", error)
    assert error < 1e-6
