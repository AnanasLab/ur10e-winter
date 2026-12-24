"""Compare table-only dynamics. No controller actions or camera feedback."""
from sorbonne_control import Env
from sorbonne_control.winter_layout import generate
from sorbonne_control.layout import INV
from sorbonne.model import objects
import numpy as np,sys,json

def run(e,seed,d):
    props=generate("ornaments", seed, count=3,diameter=d)
    b=props[2]
    t=INV @ np.array(b['pose'])
    t[:2,3]=[.22,0.]
    b["pose"]=(np.linalg.inv(INV)@t).tolist()
    be=e.scene.backend
    state=be.reset(objects(e.scene.cfg,dict(objects=[props[0],b])),e.controller.frames)
    a=[]
    for i in range(301):
        obj=state['objects']['ball0']
        p=INV@obj['pose']
        a.append([*p[:2,3]*1000, np.linalg.norm(obj['velocity'][:3])*1000,np.linalg.norm(obj['velocity'][3:]),p[2,2]])
        if i<300:
            state=be.advance(50,None)
    a=np.array(a)
    print(json.dumps(dict(seed=seed,d=d,excursion_mm=[round(float(np.linalg.norm(np.ptp(s[:,:2],axis=0))),4) for s in [a[:101],a[100:201],a[200:]]],v30_mm_s=round(a[-1,2],4),w30=round(a[-1,3],5),xy_end=a[-1,:2].round(4).tolist())),flush=True)
if __name__=="__main__":
    with Env(engine=sys.argv[1],quality='off') as e:
        for d in (50,70,80):
            for seed in [0,1,2]:
                run(e,seed,d)
