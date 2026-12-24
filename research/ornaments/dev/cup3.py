from data import *
from vision import cameras,crown
from magnets import shape,red,sites,Z,fit,lookup
from motion import rest

def measure(views,pt,report=True):
 mid=pt+[0,0.00060,0.0046];maps=[];vlist=[]
 for c in views:
  if (mid-c.o)@c.R[:,2]<.15:continue
  test=shape(c,mid,Z,cup=True)
  if test is None:continue
  vlist.append(c.name[0]);maps.append(test)
 if not maps:return
 m,s=fit(maps,mid,np.eye(4),np.array([.007,.007,.0055]),[.0012,.0004]);m-=.0043*Z
 if report:print(''.join(vlist),np.rint(s*100).astype(int).tolist(),end=' ')
 return m,s

if __name__=='__main__':
 for i in range(17,29):
  obs,R,_=read(i);vs=cameras(obs);top=crown(vs);site=np.array(list(sites(top)))[3];G=[m[:3,3] for k,m in R.items() if k.startswith('noel')];nearest=min(G,key=lambda p:np.linalg.norm(site-p));ok=np.linalg.norm(site-nearest)<.016; print(i,'yes' if ok else 'abs',end=' ');
  m,s=measure(vs,site);print('err',round(np.linalg.norm(m-nearest)*1000,1),end=' ')
  for name in ['east','north','outer']:
   if not Path(f'data/view-{i}-{name}.pkl').exists():continue
   v=cameras(read(f'view-{i}-{name}')[0]);print(name,end=' ');q=measure(v[:2],site); print(round(np.linalg.norm(q[0]-nearest)*1000,1) if q else '-',end=' ')
  print('')
