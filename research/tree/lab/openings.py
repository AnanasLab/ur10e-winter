from reasons import scene,sys,perf_counter
from next import *
from collections import Counter

def study(g,t,side,gifts,occupied=[]):
    start=perf_counter();ok=0
    for i,it in enumerate(gifts):
        opt=list(proposals([it],t,side,occupied,[]));possible=Counter((k,u)for *_,k,u in opt)
        immediate={(k,u)for _,p,*xx,k,u in proposals(gifts,t,side,occupied,[])if norm(p-it[0])<.001}
        txt='';new=[]
        for deg in np.unique(np.mgrid[-52:94:8]):
            plans=sorted([(c,j,u,a)for j,(c,p,b,r,a,k,u) in enumerate(opt) if k==deg],key=lambda v:((deg,v[2])not in immediate,v[0]))
            for c,j,u,a in plans:
                way=next(seek(g,a,side,t),None)
                if way:
                    txt+=('+'if not u else '*')if (deg,u)in immediate else 'o';new.append((deg,u));break
            else:txt+='.' if not plans else 'x'
        if new:ok+=1
        print(str(mm(it[0])).ljust(13),str(mm(it[1])).ljust(12),txt, len(immediate),len(possible),flush=True)
    return ok
if __name__=='__main__':
 g=Routes();cnt=[];t0=perf_counter()
 for seed in list(map(int,sys.argv[1:])) or [40,106,108,116,47,50,41,43,120,121,122,123]:
    n=0
    for side,t,gifts,tr in scene(seed):
        if side==-1:print(seed,mm(t),'deg= -52..92 step 8')
        n+=study(g,t,side,gifts)
    cnt.append(n);print('count',seed,n,round(np.mean(cnt),2),round(perf_counter()-t0,2),flush=True)
 g.close()
