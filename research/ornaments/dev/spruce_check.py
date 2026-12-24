import sys
sys.path.insert(0,'dev/spruce')
from planner import star_plan
from motion import rest, INV,Z,fk
from check_next import evaluate
from scenarios import make
import numpy as np

for i in [511,512,513,514,1237,1244,1265,1282,1311,1328,1549,1570]:
 cfg=make('ornaments',i).props();s=next(t for t in cfg if t['name']=='star');p=INV@np.asarray(s['pose']);x,y,z=p[:3,3];a=np.arctan2(p[1,0],p[0,0]);top=(INV@np.asarray(cfg[0]['pose']))[:3,3]+Z*.596
 cups=[((INV@np.asarray(t['pose']))[:3,3],.95) for t in cfg if t['form']=='hanger'];balls=np.array([(INV@np.asarray(t['pose']))[:3,3] for t in cfg if t['form']=='ornament']);
 plan,dt=evaluate(star_plan(rest,p[:3,3]+.108*Z,a,top,cups))
 if plan: state=f'lift {fk(plan[0][0])[0][0,2,3]:.3f} pitch {np.degrees(np.arccos(-fk(plan[0][0])[0][0,2,2])):.1f}'
 elif x>=.49 and y<=-.10: state='possible '+str(np.rint(balls[(balls[:,0]<x-.21)&(balls[:,1]>.035)]*1000).astype(int).tolist())
 else:state='stop'
 print(i,np.round([x,y,a%np.pi],3),round(max(dt)),state,flush=True)
