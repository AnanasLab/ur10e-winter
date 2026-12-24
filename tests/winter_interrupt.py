"""Exercise actual policy failures on partly solved scenes with physics and scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

from probe import assembled
from sorbonne_control import Env
from sorbonne_control.layout import pose, target_center
from sorbonne_control.runner import episode, aggregate
from sorbonne_control.tasks import make


def partial(mode):
    w = make(mode, 37, count=2 if mode == "snowmen" else 3 if mode == "ornaments" else 5)
    if mode in ("ring", "tree"):
        gift = w.specs[0]
        center = target_center(mode, w.seed)
        xy = center + ([0.129, 0] if mode == "tree" else [0, 0])
        gift["pose"] = pose(*xy, gift["size"][2] / 2 + 0.00025).tolist()
    else:
        keep = 5 if mode == "snowmen" else 4
        start = w.specs[keep]["pose"]
        assembled(w.specs)
        w.specs[keep]["pose"] = start
    return w


def run(engine, isolated=False):
    opts = {}
    if isolated:
        from sorbonne_control.isolated import Isolated

        opts["worker_class"] = Isolated
    with TemporaryDirectory() as d, Env(engine=engine, quality="off") as env:
        rows = []
        for mode in ("ornaments", "snowmen", "ring", "tree"):
            for status, action in [
                ("timeout", "time.sleep(0.34)"),
                ("policy_error", "raise RuntimeError('test failure')"),
            ]:
                path = Path(d) / (mode + status)
                policy = path.with_suffix(".py")
                policy.write_text(
                    "import time\ncalls=0\ndef policy(obs):\n"
                    "    global calls\n    calls += 1\n"
                    "    if calls == 1: return obs['q'], 0.08\n"
                    "    if calls == 2:\n        " + action +
                    "\n        return obs['q'], 0.01\n"
                    "    return {'finish':True}\n")
                result = episode(env, policy, path, task=partial(mode), limit=2,
                                 save_frames=False, **opts)
                r = json.loads((path / "result.json").read_text())
                assert result["score"] == r["score"]
                print(mode, r["status"], r["score"], r["maximum"], r["counted"], flush=True)
                if status == "timeout":
                    assert r["status"] == "finished" and r["diagnostics"]["missed_deadlines"] == 1
                    calls = [json.loads(s) for s in (path / "decisions.jsonl").read_text().splitlines()]
                    assert len(calls) == 3 and calls[1]["rejected"] == "timeout"
                    assert "accepted" not in calls[1] and calls[2]["command"] == {"finish":True}
                    assert calls[2]["tick"] - calls[1]["tick"] >= 42
                else:
                    assert r["status"].partition(":")[0] == status
                assert r["outcome"] == "partial"
                assert r["score"] == (5 if mode == "ornaments" else 1), r
                assert not r["success"]
                assert r["diagnostics"]["ticks"] - r["stop_tick"] >= 250
                rows.append(r)
        assert aggregate(rows)["points"] == 16


if __name__ == "__main__":
    run(sys.argv[1], "--isolated" in sys.argv)
