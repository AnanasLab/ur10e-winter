#!/bin/bash
# Run only against the isolated simulator. Long turns exercise measured feedback.
set -eu
d="$1"
mkdir -p "$d"
for mode in hold stress; do
    ./run -m service.projects tests/virtual/stream_$mode "$d/$mode.zip" --team Stream --task snowmen --mode policy --entry agent.py:policy --cameras
    ./run -m service.dispatch "$d/$mode.zip" "$d/$mode" --backend ursim --limit 25 > "$d/$mode.log" 2>&1 || { tail -16 "$d/$mode.log"; exit 1; }
done
./run - "$d" <<'PY'
from pathlib import Path
import sys,json,hashlib
import numpy as np
from backends.stand.servo import TRACKING_ERROR_RAD
from sorbonne_control.control import PROFILE
for mode in ("hold","stress"):
    d=Path(sys.argv[1])
    s=json.loads((d/mode/'summary.json').read_text())
    assert s["sha256"] == hashlib.sha256((d/(mode+'.zip')).read_bytes()).hexdigest()
    assert s['status']=='finished' and s['termination']=='finished',s
    rows=[json.loads(line) for line in (d/mode/'events.jsonl').read_text().splitlines()]
    q=np.array(next(r['q'] for r in rows if r['event']=='start'))
    end=rows[-1]
    assert end['event']=='stopped'
    assert end['peak_tcp_m_s']<=PROFILE.tcp_speed and end['peak_dq']<=PROFILE.joint_speed
    assert end['peak_error_rad']<=TRACKING_ERROR_RAD
    if mode=='hold':
        assert s['missed_deadlines']==0
        assert any(row['event']=='arrival' and abs(row['q'][5]-q[5]-.55)<.002 for row in rows)
        assert any(row['event']=='arrival' and abs(row['q'][0]-q[0]-.30)<.002 for row in rows)
    else:
        assert s['missed_deadlines']==1
        assert any(row['event']=='decision' and row.get('rejected')=='timeout' and row['request'].get('finish') for row in rows)
        assert any(row['event']=='decision' and 'accepted' in row and row['dq'][5]>.08 and row['request']['q_target'][5]<q[5] for row in rows)
        assert abs(s['gripper_width']-.025)<.0015
        q[5]-=.030
    assert np.max(abs(np.array(s['q'])-q))<.002
    print(mode, 'URSim OK',end)
PY
