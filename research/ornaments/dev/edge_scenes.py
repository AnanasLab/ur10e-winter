"""Find corner cases for development only. No test cases or outcomes selected."""
from scenarios import make
from motion import INV
import numpy as np
choices=[]
for i in range(1100,2000):
 cfg=make('ornaments',i).props();s=next(t for t in cfg if t['name']=='star');p=INV@np.asarray(s['pose']);x,y,z=p[:3,3];a=np.arctan2(p[1,0],p[0,0])%np.pi
 if (x>.48 and y<-.129 and .17<a<.90) or (x>.25 and y<-.15 and a<.44):
  choices.append(i);print(i,np.round([x,y,a],3),sum(t['form']=='ornament' for t in cfg),flush=True)
 if len(choices)>7:break
