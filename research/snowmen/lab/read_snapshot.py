"""Operator only: use Winter read-only observer. Save the four task views, never request movement."""
import time,os,sys
from pathlib import Path
import numpy as np, cv2 as cv
from sorbonne.model import table_pose
from sdk import observe_live
if sys.argv[1:]!=['--observe-only']:raise SystemExit('Missing --observe-only')
os.umask(0o077);cv.setNumThreads(1)
keys=['wrist','shoulder_down','left','right'];p=Path(os.environ['S'])/'runs'/('snapshot-'+str(time.time_ns()));p.mkdir(mode=0o700)
print('READ ONLY: camera + telemetry snapshot. Output:',p,file=sys.stderr,flush=True)
with observe_live() as obs:
    t=time.monotonic();last=-1;stable=None
    while True:
        dt=time.monotonic()-t;rows=obs.latest();r=rows.get('state');problems=[]
        if r is None or not 0<=r['age']<=.04 or not r['normal'] or np.max(abs(r['v']))>=.005:problems.append('state missing/stale/moving')
        for k in keys:
            a=rows.get(k)
            if not a:problems.append(k+' missing')
            elif a['q_image'] is None or a['T_base_camera'] is None or not 0<=a['age']<=.35:problems.append(k+' stale/no pose')
        if int(dt)!=last:
            last=int(dt);print('wait',last,'s:',problems,'observer errors:',dict(obs.errors),file=sys.stderr)
        if problems:stable=None
        elif stable is None:stable=dt
        if stable is not None and dt-stable>=.5 and dt>=2:break
        if dt>12:raise SystemExit('No stable snapshot: '+str(problems)+' '+str(obs.errors))
        time.sleep(.025)
    calib=obs.calibration;print('errors:',dict(obs.errors),file=sys.stderr)
# The read-only observer has closed before writing or analysing the captured frames.
data={'q':r['q'],'dq':r['v']}
for k in keys:
    a=rows[k];print(k,'seq',a['seq'],'age ms',round(a['age']*1000),file=sys.stderr)
    data[k]=np.linalg.inv(table_pose())@a['T_base_camera'];data['K'+k]=np.asarray(calib[k]['K']);data['age_'+k]=a['age']
    if not cv.imwrite(str(p/(k+'.png')),a['rgb'][:,:,::-1]):raise IOError(k)
np.savez(p/'obs.npz',**data)
print('SNAPSHOT='+str(p))
