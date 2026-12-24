"""Extract the first frame from each camera and audit the actual archive."""
import sqlite3,json,sys,hashlib
import cv2,numpy as np
from pathlib import Path
from sdk import samples,specification
from rig import extrinsics
root=Path(sys.argv[1])
shots=root/'shots'
shots.mkdir(exist_ok=True)
report={}
for task in ('tree','ornaments','snowmen'):
    out=root/task
    data=json.loads((out/'0/result.json').read_text())
    dt=specification()['motion']['dt']
    limit=data['stop_tick']*dt
    assert data['status']=='time_limit',data
    path=out/'0/session/0001.sqlite'
    digest=hashlib.sha256((root/(task+'.zip')).read_bytes()).hexdigest()
    assert json.loads((out/'summary.json').read_text())['sha256']==digest
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
        assert db.execute('pragma quick_check').fetchone()==('ok',)
        size=path.stat().st_size
        def get(kind):
            return list(db.execute("SELECT t,meta FROM samples WHERE stream=? AND t>=0 AND t<? ORDER BY t",(kind,limit)))
        acts=get('action')
        obs=get('observation')
        states=get('state')
        width=np.array([json.loads(m)['gripper_width'] for _,m in states])
        q=np.array([json.loads(m)['q'] for _,m in states])
        np.testing.assert_allclose(q[0],specification()['home'],atol=1.e-7)
        assert np.ptp(q[:,5])>.04 and np.ptp(width)>.015
        assert len(states)==data['stop_tick']
        count={}
        age=[]
        for k in ('wrist','shoulder_down','left','right'):
            row=next(samples(path,k,start=0))
            assert row['t']==0
            assert cv2.imwrite(str(shots/(task+'-'+k+'.jpg')),row['rgb'][:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])
            captures=get(k)
            frames={json.loads(m)['seq']:json.loads(m) for t,m in captures}
            count[k]=len(captures)
            assert len(frames)==len(captures)
            for t,m in obs:
                f=json.loads(m)['frames'][k]
                if f['capture']<0:continue
                a=frames[f['seq']]
                np.testing.assert_allclose(a['q_image'],f['q_image'])
                np.testing.assert_allclose(a['T_base_camera'],extrinsics(f['q_image'],k))
                assert abs(t-f['capture']-f['age'])<1e-8
                if k=='wrist':age.append(f['age'])
        assert len(set(count.values()))==1
        assert count['wrist']==data['diagnostics']['frames']
        nbytes=db.execute("select sum(length(rgb)) from samples where t>=0 and t<?",(limit,)).fetchone()[0]
        start,end=db.execute('select min(t),max(t) from samples where stream="state"').fetchone()
        report[task]=dict(data['diagnostics'],recorded=count,bytes=size,game_rgb_GB_h=nbytes/limit*3600/1e9,
            disk_GB_h=size/(end-start)*3600/1e9,recorded_duration=end-start,q5_home_deg=np.rad2deg(q[0,4]),
            q6_range_rad=np.ptp(q[:,5]),width_range_m=np.ptp(width),states=len(states),actions=len(acts),
            obs=len(obs),unique_obs=len({json.loads(m)['frames']['wrist']['seq'] for t,m in obs}),
            project=digest,seed=data['seed'],rr_ms=np.round(np.percentile(age,[50,95,100])*1000,2).tolist())
        print(task,report[task],flush=True)
(root/'metrics.json').write_text(json.dumps(report,indent=2))
