import sys,os,time,pathlib
import numpy as np
from sorbonne_control import Env
from scenarios import make
from sorbonne.model import table_pose
from rig import extrinsics,profile
from PIL import Image
S=pathlib.Path(os.environ['S']); d=S/'survey'; d.mkdir(exist_ok=True)
ts=time.monotonic();rig=profile(); inv=np.linalg.inv(table_pose()); np.set_printoptions(precision=3,suppress=True)
with Env(engine='isaac',camera_hz=1) as e:
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        t=make('snowmen',i); e.reset(t.props())
        u=d/str(i);u.mkdir(exist_ok=True)
        def poses():return np.array([inv@e.scene.truth['objects'][s['name']]['pose'] for s in t.specs])
        p0=poses(); e.capture_enabled=False; e.advance(243); p2=poses(); e.capture_enabled=True; e.advance(38);o=e.observe()
        p=poses()
        print('survey',i,round(time.monotonic()-ts,2),o['time'],o['image_age'],[s['form'] for s in t.specs],p[:,2,2].round(2))
        np.savez(u/'label.npz',p0=p0,p2=p2,p=p,forms=[s['form'] for s in t.specs])
        for k,rgb in o['images'].items():
            Image.fromarray(rgb).save(u/(k+'.png'),compress_level=1)
        np.savez(u/'obs.npz',q=o['q_image'],**{k:inv@extrinsics(o['q_image'],k) for k in o['images']},**{'K'+k:rig[k]['K'] for k in o['images']})
