from data import *
from vision import *
from motion import *
from magnets import *
from spheres import *
from transfer import *
for i in sys.argv[1:] or list(range(17,29)):
 o,R,S=read(i); rig=cameras(o);pstar,_=find_star(rig);top=crown(rig);balls=spheres(list(map(evidence,rig)));print(i, len(balls),"star",pstar.round(3),"#cups",len(sockets(rig,top)),flush=True)
 for p,s in balls:
  a,r,_=pole(rig,p); others=[q for q,_ in balls if q is not p]+[pstar];h=clearance(p,others);stage=station(p,others)
  plan=reorient(rest,p,a,*stage) if stage is not None else None
  print("p",(p*1e3).round(),"s %.2f pole %d %.2f gap %d stage"%(s,round(np.rad2deg(a)),r,round(h*1000)),None if stage is None else stage[0].round(2),"plan",plan is not None)
