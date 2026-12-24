"""Bounded, sequential validation of the stand programme in isolated URSim instances.

Run from the root of GiftsSim. Results are retained even on a failed trial.
This harness has no address option. Only the loopback controller test is invoked.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=33800)
    p.add_argument("--seeds", type=int, nargs="+", help="An ordered list instead of --start")
    p.add_argument("--normal", type=int, default=8)
    p.add_argument("--stress", type=int, default=6)
    a = p.parse_args()
    if min(a.normal, a.stress) < 0 or a.normal + a.stress < 1:
        p.error("Expected at least one trial and nonnegative counts")
    count = a.normal + a.stress
    seeds = a.seeds or list(range(a.start, a.start + count))
    if len(seeds) != count or len(set(seeds)) != count:
        p.error("Expected --normal + --stress distinct seeds")
    a.out.mkdir(parents=True, exist_ok=False)
    core = (HERE.parent / "CORE.sha256").read_bytes()
    (a.out / "CORE.sha256").write_bytes(core)
    errors = 0
    with (a.out / "index.jsonl").open("x") as summary:
        for i, seed in enumerate(seeds):
            stress = i >= a.normal
            trial = a.out / str(seed)
            cmd = [sys.executable, "-u", str(HERE / "rtde_twin.py"), str(trial), str(seed)]
            if stress:
                cmd.extend(["--rotate-drop", "--light", "--px", "1.5"])
            start = time.time()
            print("Running", seed, "stress" if stress else "nominal", flush=True)
            with trial.with_suffix(".log").open("x") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            record = dict(
                seed=seed,
                stress=stress,
                start=start,
                elapsed=round(time.time() - start, 3),
                status=rc,
                core=hashlib.sha256(core).hexdigest(),
            )
            result = trial / "result.json"
            if rc == 0 and result.exists():
                d = json.loads(result.read_text())
                record.update(
                    {
                        k: d[k]
                        for k in (
                            "mode",
                            "score",
                            "maximum",
                            "wall",
                            "estimated",
                            "moves",
                            "views",
                            "drop_signals",
                            "max_tree_tilt_deg",
                            "tree_fell_s",
                            "reasons",
                        )
                    }
                )
                record["goal_contacts"] = [
                    (tick, pair)
                    for tick, pair in d["contacts"]
                    if d["mode"] in pair and "working_surface" not in pair
                ]
            else:
                errors += 1
            line = json.dumps(record)
            summary.write(line + "\n")
            summary.flush()
            print(line, flush=True)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
