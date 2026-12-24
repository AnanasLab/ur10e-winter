"""Uncompressed RGB, fixed scene and camera poses for the border regression."""
from sorbonne_control import Env
from sorbonne_control.control import poses
from scenarios import make
from sorbonne.lens import pinhole,RIG
import cv2,numpy as np,sys
from pathlib import Path
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
with Env() as e:
    e.reset(make('snowmen',0).props())
    for name,q5 in [('90',np.pi/2),('96',1.6907963752746582)]:
        state=e.controller.x.copy()
        state[4]=q5
        for _ in range(3):rgb=e.scene.capture(*e.scene.exposure(poses(state)))
        for k,img in rgb.items():
            dest=out/(name+'-'+k+'.png')
            assert tuple(img.shape[1::-1])==tuple(RIG[k]['size'])
            assert cv2.imwrite(str(dest),img[:,:,::-1])
            print(dest.name,round(float(img[:,:,1].mean()),3),flush=True)
