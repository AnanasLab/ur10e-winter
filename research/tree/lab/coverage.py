from data import *
from motion import *
from collections import Counter
import time
g=Routes();cnt=Counter();succ=Counter();full=Counter();start=time.time()
for s in (sys.argv[1:] or [40,41,43]):
 o,truth=load(s,());ctr=truth[-1][2][:2,3]
 for k,size,t in truth[:-1]:
    p=t[:2,3];L=np.linalg.norm(ctr-p);d=(ctr-p)/L;side=int(np.sign(p[0]));a=p-.092*d;b=ctr-.196*d
    print(s,k,*np.rint(p*1000).astype(int),*np.rint(d*100).astype(int),end=': ');opts=[]
    for opt,w,q in g.choices(a,b,side,ctr):
        if not w:opts.append(opt)
        cnt[w.split(' / ')[-1][:6]]+=1
        print(w or 'ok',end=' ')
    print(opts);succ[side,bool(opts)]+=1
print(succ,cnt,round(time.time()-start,2));g.close()
