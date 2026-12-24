import sys
import numpy as np
from sorbonne_control import Env
from sorbonne_control.transfer import props,position
from examples import transfer as p
from sorbonne import CAMERAS
from PIL import Image
def frame(t,q,rgb):
    if t<0 or t in (350,400,475,500,550,600,700):
        for k,r in rgb.items():
            Image.fromarray(r).save(f'preview-{t}-{k}.jpg',quality=92)
        print(t,{k:r.shape for k,r in rgb.items()},flush=True)
with Env(engine=sys.argv[1],quality=sys.argv[2] if len(sys.argv)>2 else 'off',views=CAMERAS,on_frame=frame) as env:
    obs=env.reset(props())
    last=-1
    for i in range(110):
        action=p.policy(obs)
        obs=env.step(*action,elapsed=.001)
        if p.index!=last or i%12==0:
            last=p.index
            print('step',i,env.tick,p.index,position(env.scene.truth).round(5),round(obs['gripper_width']*1000,3),env.controller.why,env.scene.contacts,flush=True)
    print('timing', np.percentile(np.array(env.timing)*1000,[50,99,100],axis=0))
