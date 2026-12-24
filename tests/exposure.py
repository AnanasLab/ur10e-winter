from sorbonne_control import Env
from scenarios import make
from sorbonne.light import light
from sorbonne.paths import ROOT,read
import cv2,numpy as np,sys,json
from pathlib import Path
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
with Env() as e:
 for task in ('snowmen','ornaments','tree'):
    e.reset(make(task,0).props())
    p=light(); p.update(read(ROOT/'ceiling.json')); iso=p['iso']
    for ev in ([0,-.5,-1,-1.5] if task=='snowmen' else [0,-1]):
        p['iso']=iso*(2**ev)
        e.scene.renderer.device.kit.call('gfx_switch',False,p)
        for _ in range(3):rgb=e.scene.capture(*e.scene.exposure(e.controller.frames))
        for k,img in rgb.items():
            dest=out/(task+'_'+k+'_'+str(ev)+'.png')
            assert cv2.imwrite(str(dest),img[:,:,::-1])
            print(dest.name,round(float(img[:,:,1].mean()),3),round(float((img[:,:,1]==255).mean()),6),flush=True)
