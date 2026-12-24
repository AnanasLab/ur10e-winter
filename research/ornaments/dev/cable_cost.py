import json,inspect,numpy as np
from pathlib import Path
from motion import Z,rest,fk,offset,grasp,valid,ik,blocked,safe, INV
from sorbonne.model import fk as transforms
from vision import direction,cameras,crown,find_star
from magnets import sites,sockets
import planner, time
from data import read

def slack(q, cups):
    # Even a slack cable must reach from one anchor to the other via the
    # obstacle. Favour the hand orientation taking the cups out of reach.
    links = transforms(q, 0)
    distance = 0
    for link, x, y, z in [('forearm_link', 0.043, -0.05, 0.45), ('tool0', 0.045, -0.078, -0.003)]:
        anchor = (INV @ links[link] @ [x, y, z, 1])[:, :3]
        distance += np.linalg.norm(anchor[:, None] - cups, axis=2)
    return distance.min(1)

src=inspect.getsource(planner.star_plan).replace('def star_plan(q0, p, a, top):','def star_plan(q0, p, a, top, cups, weight=22):').replace('    for i in np.argsort(score):', '''    span = slack(q[:, 2], cups)
    cost = score + weight * np.maximum(.478 - span, 0)
    for i in np.argsort(cost):''').replace('return list(zip(plan[1:], widths[1:]))','return (np.round(args[i],2).tolist(),round(float(score[i]),2), round(1000*span[i]),round(max(dist[i]),2).item())'); exec(src)

def check(p,a,top,cups):
 t=time.monotonic();s1=star_plan(rest,p,a,top,cups,0);s2=star_plan(rest,p,a,top,cups,24);s3=star_plan(rest,p,a,top,cups,34);
 print(s1,s2 if s2!=s1 else 'same',s3 if s3!=s2 else 'same',int(1000*(time.monotonic()-t)/3),'ms',flush=True)
if __name__=='__main__':
 for i in range(17,29):
  obs,R,_=read(i);v=cameras(obs);top=crown(v);p,a=find_star(v); cups=[c for c,s in sockets(v,top)]
  if cups:print(i,end=' ');check(p,a,top,cups)
 for i in (511,512,513):
  path=Path(f'runs/final-{i}/0/decisions.jsonl');Q=[]
  if not path.exists():continue
  for h in map(json.loads,path.open()):
   if len(Q)>5:break
   if 'command' not in h:continue
   q=np.array(h['command']['q_target']);
   if not len(Q) or np.max(abs(q-Q[-1]))>.001:Q.append(q)
  refs=json.loads(path.with_name('manifest.json').read_bytes())['objects'];c=INV@np.asarray(next(x['pose'] for x in refs if x['name']=='fir'));top=c[:3,3]+Z*.596
  f=fk(Q)[0][3];p=f[:,3]+f[:,:3]@offset(.03); a=np.arctan2(-f[0,0],f[1,0]);print(i,end=' ');check(p,a,top,[(INV@x['pose'])[:3,3] for x in refs if x['form']=='hanger'])
