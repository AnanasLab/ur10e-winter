"""Fixed jaw bench for a Winter ball. Gravity loads its off-axis cup."""
import sys,json
from pathlib import Path
import numpy as np
from sorbonne.model import objects, Q0, RUBBER_PADS
from sorbonne_control.control import poses, target
from sorbonne_control.winter_layout import generate
from sorbonne_control import Env

def clamp(e,d,compression,params=None,spin=0.,mass=None):
    f=poses(target(Q0,(d-2*compression)*.001))
    l,r=[f[k][:3,3] for k in sorted(RUBBER_PADS)]
    axis=(l-r)/np.linalg.norm(l-r)
    up=np.cross(axis,[0.,0.,1.])
    up/=np.linalg.norm(up)
    start=(l+r)*.5
    s=generate("ornaments",4,count=3,diameter=d)
    b=s[2]
    if params is not None: b["winter"]["bench"]=params
    if mass: b['mass']=mass
    t=np.eye(4)
    t[:3,:3]=np.column_stack((axis,np.cross(up,axis),up))
    t[:3,3]=start
    b["pose"]=t.tolist()
    b["velocity"]=[0,0,0,*(axis*spin)]
    backend=e.scene.backend
    st=backend.reset(objects(e.scene.cfg,{"objects":[s[0],b]}),f)
    ball=st["objects"]["ball0"]
    pad=[sum(c['normal_N'] for c in st['contacts'] if k in (c['a'],c['b']) and 'ball0' in (c['a'],c['b'])) for k in sorted(RUBBER_PADS)]
    slip=np.degrees(np.arccos(np.clip(ball["pose"][:3,2]@up,-1,1)))
    drop=(start-ball["pose"][:3,3])[2]*1000
    open_f=poses(target(Q0,(d+12)*.001))
    st2=backend.advance(1,{k: np.array([v]) for k,v in open_f.items()})
    for _ in range(50): st2=backend.advance(1,None)
    fall=(ball["pose"][2,3]-st2['objects']['ball0']['pose'][2,3])*1000
    row=dict(d=d,compression=compression,params=params,spin=spin,weight=b["mass"],
             N=np.round(pad,5).tolist(),deg=round(slip,4),drop=round(drop,4),release=round(fall,4))
    print(json.dumps(row),flush=True)
    return row

if __name__=="__main__":
    with Env(engine=sys.argv[1],quality="off") as e:
        if 'grid' in sys.argv:
            import sorbonne
            if not (Path(sorbonne.__file__).parents[1]/"PAD_BENCH_ONLY").exists():
                raise RuntimeError("Run tests/pad_sweep.py to create an isolated worker first")
            for k in [0,20000]:
                for p in [0,.5,1,2,3,5]:
                    for v in [0,3.]:
                        clamp(e,70,.1,[p,k,25],v)
        else:
            for d in [50,70,80]:
                weak,firm,strong=[clamp(e,d,c) for c in (.025,.10,.5)]
                if sys.argv[1] == 'isaac':
                    assert weak["deg"]>firm["deg"] and min(strong["N"])>max(firm["N"])
                    assert firm["release"]>40 and strong["release"]>40
            # A nearly unloaded pinch must not retain a sphere in mid-air.
            loose=clamp(e,70,.002)
            if sys.argv[1] == 'isaac':
                assert loose['drop']>50,loose
