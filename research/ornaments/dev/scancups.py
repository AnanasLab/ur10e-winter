from data import *
from vision import cameras, crown
from magnets import sockets, sites
from motion import rest
from collections import Counter
import time

def collect():
 hits=Counter();target=Counter();bad=Counter();absent=Counter();off=Counter();caps=[];moved=[]
 for f in sorted(Path('data').glob('*-starcheck.pkl')):
  o,r,_=read(f.stem); v=cameras(o);top=crown(v)
  if top is None:continue
  U=np.array(list(sites(top))); ix=lambda p: int(np.linalg.norm(U-p,axis=1).argmin())
  t=time.monotonic();arr=sockets(v,top);caps.append((time.monotonic()-t)*1000)
  actual={ix(m[:3,3]):m for k,m in r.items() if k.startswith('noel')}; names=[0,1,2,7,8,12,13]; pk=[j for j in names if j in actual];hz=[j for j in pk if np.linalg.norm(actual[j][:3,3]-U[j])<.009];bad.update(set(pk)-set(hz));moved.extend(((f.stem,j) for j in set(pk)-set(hz)));target.update(hz);loc={ix(m):s for m,s in arr}
  hits.update(set(hz)&set(loc));absent.update(set(loc)-set(pk));off.update(set(loc)-set(hz));
 print('n',len(caps),'ms',np.round(np.percentile(caps,[50,95,100]),1));print('true',target,'hit',hits,'absent',absent,'moved',bad,off);print(*moved)
if __name__=='__main__':collect()
