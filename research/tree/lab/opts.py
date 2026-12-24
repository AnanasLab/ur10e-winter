from data import *
from agent import *
import time
g=Routes();t=time.time();tot=[]
for i in list(map(int,sys.argv[1:])) or list(range(40,56))+list(range(100,136)):
 o,truth=load(i,('left','right'));p=treetop(o);print(i,mm(p));occ=[];tried=[]
 for side in (-1,1):
    gifts=look(scan(i,side,o),p,side);print('side',side,[mm(x)for x,*_ in gifts]);
    for j in range(7):
        a=choose(g,gifts,p,side,occ,tried);
        if not a:break
        q,x,b=a;tried.append(x);occ.append(b);gifts=[z for z in gifts if norm(z[0]-x)>.06]
 tot.append(len(occ));print('count',i,tot[-1],round(np.mean(tot),2),round(time.time()-t,1),flush=True)
g.close()
