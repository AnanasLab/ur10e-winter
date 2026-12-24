"""End-to-end policies with the production controller, isolated workers and scoring."""

from pathlib import Path
import sys, json
import numpy as np
from PIL import Image
from sorbonne_control.gifts import Gifts
from sorbonne_control.runner import episode, encode, replay
from sorbonne_control.layout import INV
from sorbonne_control import Env


def main(root, engine, quality):
    root = Path(root)
    with Env(engine=engine, quality=quality, views=("shoulder_down",)) as env:
        for name, mode, policy, expected, status in [
            ("lift", "ring", "examples/one_gift.py", 1, "finished"),
            ("push", "tree", "examples/under_tree.py", 1, "finished"),
            ("fall", "tree", "tests/tip.py", 0, "tree_fell"),
            ("limit", "ring", "examples/finish.py", 0, "time_limit"),
        ]:
            d = root / name
            t = Gifts(mode, 0, demo=name != "limit")
            r = episode(env, policy, d, task=t, limit=0.08 if name == "limit" else 12)
            trace = [
                json.loads(x) for x in (d / "steps.jsonl").read_text().splitlines()
            ]
            cmd = [
                json.loads(x) for x in (d / "decisions.jsonl").read_text().splitlines()
            ]
            for a in cmd:
                assert set(a["obs"]) == {
                    "q",
                    "dq",
                    "time",
                    "image",
                    "images",
                    "q_image",
                    "image_age",
                    "gripper_width",
                    "motion_blocked",
                }
                obs = a["obs"]
                assert obs["images"] == (
                    {} if quality == "off" else {"shoulder_down": obs["image"]}
                )
            if quality == "rtx-speed":
                renderer = env.scene.renderer
                meta = json.loads((d / "manifest.json").read_text())
                assert meta["background"] == renderer.bgmode == "hybrid"
                assert meta["camera_profile"] and renderer.color.enabled
                assert renderer.background_active and renderer.stream.h.splat_count
                assert set(env.scene.specs) <= set(renderer.stream.h.mask.names)
            if quality != "off":
                assert cmd[0]["obs"]["image"]
                Image.fromarray(
                    env.scene.capture(
                        env.controller.frames, env.scene.truth["objects"]
                    )["shoulder_down"]
                ).save(d / "final.png")

            def point(row):
                return (INV @ row["objects"]["gift4"]["pose"])[:3, 3]

            stats = dict(
                lift_mm=round(
                    1000 * (max(point(row)[2] for row in trace) - point(trace[0])[2]), 3
                ),
                displacement_mm=round(
                    1000 * np.linalg.norm(point(trace[-1]) - point(trace[0])), 3
                ),
                num_frames=len(list((d / "frames").glob("*.png"))),
            )
            valid = r["score"] == expected and r["status"] == status
            if name == "lift":
                valid = valid and stats["lift_mm"] > 50 and r["counted"] == ["gift4"]
                valid = valid and any(
                    all(
                        [
                            f"{k}_inner_finger_pad" in sum(z["contacts"], [])
                            for k in ["left", "right"]
                        ]
                    )
                    for z in trace
                )
            if status == "finished":
                valid = valid and cmd[-1].get("command") == {"finish": True}
            if status == "tree_fell":
                valid = valid and r["tree_fell_s"] is not None
            if status != "tree_fell":
                valid = valid and len(trace) >= r["stop_tick"] + 250
            if quality == "off" and name == "lift":
                stats["replay_error"] = replay(env, d)
                valid = valid and stats["replay_error"] < 0.0001
            print(encode(dict(name=name, ok=bool(valid), **stats, **r)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
