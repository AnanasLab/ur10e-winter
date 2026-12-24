import json
from pathlib import Path
import inspect
from motion import Z,rest,fk,offset,grasp,valid,ik,blocked,safe, INV
from sorbonne_control.control import poses,target
from sorbonne.lead import ends
from vision import direction
from magnets import sites
import planner, numpy as np
src=inspect.getsource(planner.star_plan).replace('return list(zip(plan[1:], widths[1:]))','yield args[i],score[i],plan[1:]'); exec(src)

def check(p,a,top):
 c=np.array(list(sites(top)))[12];lst=[]
 for b,s,Q in star_plan(rest,p,a,top):
  q=Q[2];frames=poses(target(q,.030));h=ends(frames)@INV[:3,:3].T+INV[:3,3];margin=np.linalg.norm(h-c,axis=1).sum()-.45
  m=(tuple(np.rint(h[:,:2].ravel()*1000).astype(int).tolist()), round(1000*margin),np.rint((INV@frames['tool0'])[:3,3]*1000).astype(int).tolist());lst.append((np.round(b,2).tolist(),round(float(s),2),*m))
  if len(lst)>=15: break
 print(*lst,sep='\n')
if __name__=='__main__':
 p=Path('runs/final-512/0/decisions.jsonl');Q=[]
 for h in map(json.loads,p.open()):
  if len(Q)>5:break
  if 'command' not in h:continue
  q=np.array(h['command']['q_target']);
  if not len(Q) or np.max(abs(q-Q[-1]))>.001:Q.append(q)
 c=INV@np.asarray(next(x['pose'] for x in json.loads(p.with_name('manifest.json').read_bytes())['objects'] if x['name']=='fir'));top=c[:3,3]+Z*.596
 f=fk(Q)[0][3];p=f[:,3]+f[:,:3]@offset(.03); a=np.arctan2(-f[0,0],f[1,0]);print(p,a,top);check(p,a,top)
