from data import *
from motion import *
from sorbonne_control import Env
from sorbonne_control.control import poses
from scenarios import make
from rig import profile,extrinsics
from PIL import Image
import time
with Env(engine='isaac',views=('wrist',)) as env:
 for seed in list(range(40,56))+list(range(100,136)):
    t=time.time()
    r=T/'frames'/str(seed);r.mkdir(exist_ok=True)
    task=make('tree',seed)
    env.reset(task.props());task.attach(env)
    for side in (-1,1):
        q=perch(side); name="wide"+str(side)
        pose=poses(target(q,WIDTH))
        frame=env.scene.capture(*env.scene.exposure(pose))['wrist']
        Image.fromarray(frame).save(r/(name+'.png'),compress_level=1)
    print(seed,round(time.time()-t,3),flush=True)
    env.scene.monitor=None
