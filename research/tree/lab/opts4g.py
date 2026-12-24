from data import *
from v4c import look4 as look
from groups import *
from time import perf_counter
from collections import Counter

def opts(seed,g,choose=choose):
 o,truth=load(seed,('left','right'));t=treetop(o);print('seed',seed,mm(t));occ=[];tried=[];ts=times(np.vstack((Q0,g.look[-1])))[-1]+times(np.vstack((g.look[-1],Q0,g.look[1])))[-1];err=0
 for side in (-1,1):
    gifts=look(scan(seed,side,o),t,side)
    for j in range(7):
        a=choose(g,gifts,t,side,occ,tried);
        if not a:break
        q,x,b,r=a;tried.append(x);occ.append((b,r));gifts=[z for z in gifts if norm(z[0]-x)>.059]
        if min(norm(v[:2,3]-x)for k,d,v in truth[:-1])>.024:err+=1
        ts+=times(q)[-1]
    print('left',side,[mm(x)for x,*_ in gifts]);
 return len(occ),round(ts),err
if __name__=='__main__':
 g=Routes();t0=perf_counter();tot=[];errors=0
 for seed in list(map(int,sys.argv[1:])) or [40,47,108,116,41,43,50,106,120,121,122,123]:
    n,t,e=opts(seed,g);tot.append(n);errors+=e;print('count',seed,n,t,round(np.mean(tot),2),'err',errors,round(perf_counter()-t0,2),flush=True)
 g.close()
