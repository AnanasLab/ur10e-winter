"""Collect orientation at rest as a prior. Discard layout & horizontal position."""
import sys,os,time,pathlib
import numpy as np
from sorbonne_control import Env
from scenarios import make
from sorbonne.model import table_pose
S=pathlib.Path(os.environ['S']); inv=np.linalg.inv(table_pose()); np.set_printoptions(precision=4,suppress=True)
ts=time.monotonic(); samples={};h={'base':24.,'scarf':25.5,'hat':26.,'pompom':26.,'earmuffs':20.}
with Env(engine='isaac',quality='off') as e:
    for i in range(int(sys.argv[1]),int(sys.argv[2])):
        t=make('snowmen',i,count=5); e.reset(t.props()); e.advance(221)
        for spec in t.specs:
            p=inv@e.scene.truth['objects'][spec['name']]['pose'];f=spec['form']
            samples.setdefault(f,[]).append(np.r_[p[2,:3],p[2,3]*1000+h[f]*p[2,2]])
        if (i+1)%10==0:
            print('rest',i,round(time.monotonic()-ts,2),[len(v) for v in samples.values()]);np.savez(S/'lab/rest.npz',**samples)
