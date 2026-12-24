from data import *
from agent import *
from slant import *
from time import perf_counter
from collections import Counter
class Route(Routes):
 def choices(self,a,b,side,tree):
    for opt,q in possible(self,a,b,side,tree):yield opt,'',wrap(self,q,side,tree)
def opts(seed,g):
 o,truth=load(seed,('left','right'));t=treetop(o);print('seed',seed,mm(t));occ=[];tried=[];ts=0
 for side in (-1,1):
    gifts=look(scan(seed,side,o),t,side)
    for j in range(7):
        a=choose(g,gifts,t,side,occ,tried);
        if not a:break
        q,x,b=a;tried.append(x);occ.append(b);gifts=[z for z in gifts if norm(z[0]-x)>.06]
        ts+=times(q,.135)[-1]
    print('left',side,[mm(x)for x,*_ in gifts]);
 return len(occ),round(ts)
if __name__=='__main__':
 g=Route();t0=perf_counter();tot=[]
 for seed in list(map(int,sys.argv[1:])) or [40,47,108,116,41,43,50,106,120,121,122,123]:
    n,t=opts(seed,g);tot.append(n);print('count',seed,n,t,round(np.mean(tot),2),round(perf_counter()-t0,2),flush=True)
 g.close()
