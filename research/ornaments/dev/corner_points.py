import sys
sys.path.insert(0,'dev/fir_sync')
import numpy as np
from scenarios import make
from motion import INV
from hang import *
from check_bottom import evaluate

for i in [1237,1244,1265,1282,1311,1328,1549]:
 cfg=make('ornaments',i).props();s=next(t for t in cfg if t['name']=='star');p=INV@np.asarray(s['pose']);x,y,z=p[:3,3];a=np.arctan2(p[1,0],p[0,0]);top=(INV@np.asarray(cfg[0]['pose']))[:3,3]+Z*.596
 balls=[(INV@np.asarray(t['pose']))[:3,3] for t in cfg if t['form']=='ornament']
 print('scene',i,'x y',round(x,3),round(y,3))
 for b in balls:
    if b[1]<.016:continue
    others=[k for k in balls if k is not b]
    plan,dt=evaluate(grab(rest,b,AZ,.013,False,others))
    n,dt=evaluate(grab(rest,b,AZ,.013,True,others))
    m = [u.round(3).tolist() for u in stations(b,others,n) if u[1]>.10] if n else []
    print(' ',(b*1000).round().astype(int).tolist(),'old',b[0]+.013<x-.21,'station choices',len(m),'direct',bool(plan),'pick',bool(n))
