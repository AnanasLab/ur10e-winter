"""Read an official episode directory after execution. No imports from the policy.

The evaluator runs at 500 Hz. Its result.json is authoritative. The logged
125 Hz poses below are for diagnosis and cannot replay all substeps.
"""

from pathlib import Path
from collections import deque
from math import dist, hypot
import argparse
import json


def tail(path, count):
    # Avoid scanning gigabytes of joint history to inspect the settling window.
    with path.open("rb") as f:
        end = f.seek(0, 2)
        chunk = b""
        while chunk.count(b"\n") < count + 1 and end:
            n = min(end, 131072)
            end -= n
            f.seek(end)
            chunk = f.read(n) + chunk
    return [json.loads(line) for line in deque(chunk.splitlines(), count)]


def settle(rows, objects):
    ids = {item["name"]: item for item in objects if item["name"].startswith("gift")}
    output = {}
    for key, meta in ids.items():
        positions = [[axis[3] for axis in r["objects"][key]["pose"][:3]] for r in rows]
        speeds = [r["objects"][key]["velocity"] for r in rows]
        pairs = [p for p in rows[-1]["contacts"] if key in p]
        output[key] = dict(
            form=meta["form"],
            mass_g=round(meta["mass"] * 1000, 2),
            touches=[b if a == key else a for a, b in pairs],
            diameter_mm=round(max(dist(a, b) for a in positions for b in positions) * 1000, 6),
            peak_mm_s=round(max(hypot(*v[:3]) for v in speeds) * 1000, 4),
            peak_rad_s=round(max(hypot(*v[3:]) for v in speeds), 6),
            above_10_mm_s=sum(hypot(*v[:3]) > 0.010 for v in speeds),
        )
    return output


def audit(path):
    result = json.loads((path / "result.json").read_text())
    manifest = json.loads((path / "manifest.json").read_text())
    contacts = json.loads((path / "contacts.json").read_text())
    goal = result["mode"]
    relevant = [e for e in contacts if goal in e["pair"] and "working_surface" not in e["pair"]]
    configuration = {
        k: manifest[k]
        for k in (
            "profile",
            "engine",
            "quality",
            "background",
            "cameras",
            "hz",
            "physics_hz",
            "policy_hz",
            "camera_hz",
            "limit_s",
            "calibration",
            "policy_sha256",
        )
    }
    window = tail(path / "steps.jsonl", 62)
    return dict(
        episode=path.name,
        settings=configuration,
        result=result,
        goal_contacts=relevant,
        samples=len(window),
        range_ticks=[window[0]["tick"], window[-1]["tick"]] if window else [],
        final=settle(window, manifest["objects"]) if window else {},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    args = p.parse_args()
    for path in sorted(args.episode.glob("*/result.json"), key=lambda v: int(v.parent.name)):
        print(json.dumps(audit(path.parent), ensure_ascii=False))


if __name__ == "__main__":
    main()
