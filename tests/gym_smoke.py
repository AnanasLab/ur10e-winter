"""One real-time environment per process. No hardware."""
from runtime.episode import Simulation
import json,time,sys
from pathlib import Path
import numpy as np
mode=sys.argv[1]
root=Path(sys.argv[2])
limit=float(sys.argv[3])
engine=sys.argv[4] if len(sys.argv)>4 else 'isaac'
with Simulation(mode,engine=engine,quality='off' if engine=='mujoco' else 'rtx-speed',limit=limit,recording=None if str(root)=='-' else root) as env:
    obs,_=env.reset(seed=0)
    q=obs['q'].copy()
    i=0
    while True:
        t=obs['time']
        cmd=q.copy()
        cmd[5]+=.055*np.sin(t*3)
        obs,reward,terminated,truncated,info=env.step((cmd,.04))
        i+=1
        if truncated or terminated:break
    print(json.dumps(info,default=lambda v:v.tolist()),flush=True)
    assert truncated and i>1
if str(root)!='-':print('bytes',sum(f.stat().st_size for f in root.glob('*.sqlite')))
