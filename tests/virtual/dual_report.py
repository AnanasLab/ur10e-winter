"""Verify matching participant packages, terminal states and measured overlap."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
expected = {
    "pair": ["succeeded","succeeded","rejected","succeeded","succeeded",
             "succeeded","canceled","canceled","succeeded"],
    "cancel": ["rejected","rejected","canceled","succeeded"],
}
for mode in ("pair","both","cancel"):
    digest = hashlib.sha256((root/(mode+".zip")).read_bytes()).hexdigest()
    for engine in ("ursim","isaac"):
        folder = root/(mode+"-"+engine)
        result = json.loads((folder/"summary.json").read_text())
        assert result["sha256"] == digest and result["backend"] == engine and not result["ranked"]
        episode = result["episodes"][0] if engine == "isaac" else result
        assert episode["status"] == "finished", episode
        if mode in expected:
            states = [cmd["status"] for cmd in episode["commands"]]
            assert states == expected[mode], states
        if engine == "ursim":
            events = [json.loads(s) for s in (folder/"events.jsonl").read_text().splitlines()]
            assert any(r["event"]=="arrival" and r["samples"]>0 for r in events)
            if mode != "cancel":
                moving = [e for e in events if e["event"]=="feedback" and abs(e["dq"][5])>.005]
                print(mode, "POS updates with J6 in motion",len(moving))
                assert len(set(e['pos'] for e in moving)) >= 2
                assert abs(episode["gripper_width"]-(.045 if mode=="both" else .005))<.0015
        print(mode,engine,digest,"OK")
