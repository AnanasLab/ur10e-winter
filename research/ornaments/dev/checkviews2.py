from data import *
from vision import cameras,crown
from hang import *
from magnets import sites,in_hand
from rig import extrinsics

def route(name):
 o,R,(k,w,b,cup,tcp)=read(name+'-seen'); vs=cameras(o); top=R['leader'][:3,3]+Z*.596
 cup=read(name+'-check')[2][-2];g=offset(w)+Z*.017;eye=in_hand(vs,tcp,g,cap(w,b,g));it=contact(INSPECT,[(cup,1.)],top,w,eye)
 try:
    while True:next(it)
 except StopIteration as e:target,bridge,path=e.value
 i=np.linalg.norm(np.array(list(sites(top)))-target,axis=1).argmin()
 t=fk(path[0])[0][0];p=t[:,:3]@eye+t[:,3];ax=t[:,:3]@(eye-g);ax/=np.linalg.norm(ax);pro=[]
 for c in vs:
    a=INV@extrinsics(path[0],c.name);c.o=a[:3,3];c.R=a[:3,:3];c.P=c.K@c.R.T
    x,y=c.project(p);cos=np.dot(c.o-p,ax)/np.linalg.norm(c.o-p);z=(p-c.o)@c.R[:,2]
    if 15<x<c.w-15 and 15<y<c.h-15 and z>.05 and cos>.05:pro.append('%s:%.2f/%d'%(c.name,cos,round(c.K[0,0]*.013/z)))
 print(name,i,w,pro)
if __name__=='__main__':
 for file in sorted(Path('data').glob('*-seen.pkl')):
  if file.name.split('-')[0] not in ('fir','sprig'):continue
  try:route(file.stem[:-5])
  except Exception as e:continue
