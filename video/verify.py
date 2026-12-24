"""Verify decode of every frame and sidecar, no source changes."""
from pathlib import Path
import json,subprocess as sp,sys
from winter_video import connect,is_sim,present,STAND_CAMERAS
db=connect(Path(sys.argv[1]))
p=Path(sys.argv[2])
info=json.loads((p/'summary.json').read_text())
expected=set(present(db,info['start'],info['end'])) if is_sim(db) else set(STAND_CAMERAS)
found={v['camera'] for v in info['streams']}
if not expected or found!=expected or len(found)!=len(info['streams']):
    raise SystemExit(f'Incomplete or unexpected streams. Missing {sorted(expected-found)}, extra {sorted(found-expected)}')
for v in info['streams']:
    k=v['camera']
    stream=list(db.execute('select t,meta from samples where stream=? and t>=? and t<? order by t',(k,info['start'],info['end'])))
    side=[json.loads(line) for line in (p/(k+'.jsonl')).read_text().splitlines()]
    assert len(side)==len(stream)==v['frames']
    assert all(r==dict(frame=i,t=t,seq=json.loads(meta)['seq']) for i,(r,(t,meta)) in enumerate(zip(side,stream)))
    count=sp.check_output(['ffprobe','-v','error','-threads','3','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(p/(k+'.mp4'))])
    assert int(count)==len(side)
    print(k,len(side),'frames decoded, timestamps and IDs match',flush=True)
