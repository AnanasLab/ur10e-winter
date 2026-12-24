from pathlib import Path
import time,sys,pickle
import numpy as np
from sorbonne_control import Env
from scenarios import make
from rig import profile,extrinsics
from sorbonne_control.layout import INV
from PIL import Image
T=Path(__file__).resolve().parents[1]
with Env(engine="isaac") as env:
 for seed in range(int(sys.argv[1]),int(sys.argv[2])):
    t=time.time()
    r=T/"frames"/str(seed);r.mkdir(exist_ok=True)
    task=make("tree",seed)
    o=env.reset(task.props());task.attach(env)
    o["frames"]={k:dict(K=profile()[k]["K"],T_base_camera=extrinsics(o["q_image"],k),capture=-o["image_age"]) for k in o["images"]}
    for k,i in o.pop("images").items():Image.fromarray(i).save(r/(k+".png"),compress_level=1)
    del o["image"]
    with open(r/"obs.pkl","wb") as f:pickle.dump(o,f)
    truth=[(s["form"],s["size"],INV@env.scene.truth["objects"][s["name"]]["pose"]) for s in task.props()]
    with open(r/"eval.pkl","wb") as f:pickle.dump(truth,f)
    print(seed,round(time.time()-t,3),flush=True)
    if seed==int(sys.argv[1]):
        tt=time.time();env.advance(125);print("1s real",time.time()-tt,flush=True)
    env.scene.monitor=None
