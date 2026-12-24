#!/bin/bash
set -eu
d="$1"
mkdir -p "$d"
./run -m service.projects tests/virtual/stream "$d/stream.zip" --team Stream --task snowmen --mode gym --entry agent.py:run --cameras
./run -m service.dispatch "$d/stream.zip" "$d/ursim" --backend ursim --limit 25 >"$d/ursim.log" 2>&1 || { tail -16 "$d/ursim.log"; exit 1; }
./run - "$d" <<'PY'
import sys,json,hashlib
from pathlib import Path
from sorbonne_control.control import HOME
d=Path(sys.argv[1])
s=json.loads((d/'ursim/summary.json').read_text())
assert s["sha256"] == hashlib.sha256((d/'stream.zip').read_bytes()).hexdigest()
assert s['status']=='finished' and s['termination']=='finished' and s['missed_deadlines']==1,s
rows=[json.loads(line) for line in (d/'ursim/events.jsonl').read_text().splitlines()]
assert [r['event'] for r in rows[:3]] == ['home','home_arrival','start']
assert abs(rows[0]['q'][4] - HOME[4]) > .1
assert rows[0]['pos'] == rows[1]['pos'] == rows[2]['pos']
assert all(max(abs(HOME[:6] - r['q'])) < .002 for r in rows[1:3])
assert rows[1]['events'][0][0] == 'arrival'
q=rows[2]['q'][5]
decisions=[r for r in rows if r['event']=='decision']
assert max(abs(HOME[:6]-decisions[0]['q'])) < .002
discarded=[i for i,r in enumerate(decisions) if r.get('rejected')=='timeout']
assert len(discarded)==1
i=discarded[0]
assert decisions[i]['request']=={'finish':True}
assert decisions[i+1]['q'][5]<decisions[i]['q'][5]
assert any(r['dq'][5]>.08 and r['request'].get('q_target',[0]*6)[5]<q and 'accepted' in r for r in decisions)
assert any(r['dq'][5]<-.08 for r in decisions)
moving=[r for r in rows if r['event']=='feedback' and abs(r['dq'][5])>.005]
assert len(set(e['pos'] for e in moving))>=2
assert abs(s['q'][5]-(q-.030))<.002 and abs(s['gripper_width']-.025)<.0015
print("URSim OK",len(decisions),"decisions",len(moving),"moving POS updates",s)
PY
