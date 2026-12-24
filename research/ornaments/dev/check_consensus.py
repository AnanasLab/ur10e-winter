"""Support for the same location in two sets of camera observations."""
from window_test import *
import math
from motion import Z

def test():
    errs=Counter();res=[]
    for path in sorted(Path('data').glob('*-starcheck.pkl')):
        name=path.stem.split('-'); seed=int(name[1]);
        if seed<17 or seed>28:continue
        o,R,_=read(path.stem); v=cameras(o)
        if max(abs(o['q']-rest))>.004:continue
        o0,R0,_=read(seed);old=cameras(o0);top=crown(old)
        if top is None:continue
        s=np.array(list(sites(top)))
        actual={int(np.linalg.norm(s-t[:3,3],axis=1).argmin()):t[:3,3] for k,t in R.items() if k.startswith('noel')}
        pos=lambda views: {i:(score,err) for i,_,score,err,_ in measure(views,top,actual)}
        a=pos(old);b=pos(v)
        for i,k in a.items():
            good=i in actual and np.linalg.norm(s[i]-actual[i])<.009
            before=a[i][0];after=b[i][0];err=0
            for t in [.62,.56,.52,.45,.36]:
                yes=min(before,after)>t
                errs[t,'good' if good else 'none',yes]+=1
            if max(before,after)>.35 and min(before,after)<.75:res.append((path.stem,i,good,round(float(before),2),round(float(after),2)))
    print('paired captures, correct/false detections',errs);print(*res[:15],sep='\n')
if __name__=='__main__':test()
