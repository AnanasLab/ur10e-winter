import hashlib, json, sys
from pathlib import Path

root = Path(sys.argv[1])
for mode in ("portable","async","cancel"):
    digest = hashlib.sha256((root/(mode+".zip")).read_bytes()).hexdigest()
    for engine in ("isaac","ursim"):
        folder = root/(mode+"-"+engine)
        result = json.loads((folder/"summary.json").read_text())
        assert result["sha256"] == digest and result["backend"] == engine and not result["ranked"]
        episode = result["episodes"][0] if engine == "isaac" else result
        assert episode["status"] == "finished"
        if mode != "portable":
            states = [cmd["status"] for cmd in episode["commands"]]
            expected = ["rejected","rejected","canceled","succeeded"] if mode=="cancel" else ["succeeded"]*2
            assert states == expected, states
        if engine == "ursim":
            events = [json.loads(s) for s in (folder/"events.jsonl").read_text().splitlines()]
            assert any(r["event"]=="arrival" and r["samples"]>0 for r in events)
            delta = episode["q"][5]-events[0]["q"][5]
            assert abs(delta - (0. if mode=="cancel" else .02)) < .002
            if mode != "cancel":
                assert abs(episode["gripper_width"]-.045)<.0015
        print(mode,engine,digest,"OK")
