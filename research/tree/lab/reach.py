from mesh import *
from agent import *
from collections import Counter
C=Counter()
def why(g,a,b,side,c,flip=1):
    errs=Counter();opts=[]
    for pitch in (.57,.68,.78):
        for tilt in (.18,-.21,-.51):
            v,r=stroke(a,b,pitch,tilt,flip);q,ok=ik(v,r)
            if not ok[:2].all():errs['ik0']+=1;continue
            if not ok[2:-3].all():errs['ikm']+=1;continue
            if not ok[-3]:errs['ikE']+=1;continue
            if not ok[-2:].all():errs['ikR']+=1;continue
            if abs(np.diff(q,axis=0)).max()>1.:errs['gap']+=1;continue
            w=np.vstack((g.look[side],q,g.look[side]));err=next((str(idx if idx<2 else idx-len(w)+1 if idx>=len(w)-5 else 'M')+':'+g.fail(w[idx:idx+2])for idx in range(len(w)-1) if g.fail(w[idx:idx+2])),None)
            if err:errs[err.split('_link')[0]]+=1;continue
            err=clear(w,c)
            if err<.006:errs['fir']+=1;continue
            opts.append([pitch,tilt]);break
        if opts:break
    if opts:return 'yes'
    return errs.most_common(1)[0][0]

def check(g,seed):
 o,truth=load(seed,('left','right'));c=treetop(o);print(seed,mm(c))
 for side in (-1,1):
    gifts=look(scan(seed,side,o),c,side)
    for i,(p,sz,_,area) in enumerate(gifts):
        print('%4d,%4d w%3d,%3d:'%(*mm(p),*mm(sz)),end=' ');opts=Counter();cnt=[]
        for ang in range(-48,90,12):
            dir=np.array([side*np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);goal=c+dir*.134; d=goal-p;d/=np.linalg.norm(d)
            a=p-.094*d;b=goal-.063*d
            if abs(a[0])>.638 or abs(a[1])>.253:opts['edge']+=1;continue
            cause=why(g,a,b,side,c)
            if cause=='yes':cnt.append(ang)
            opts[cause]+=1
        print(cnt,opts.most_common(3));C.update(opts)
if __name__=='__main__':
 g=Routes()
 for seed in sys.argv[1:]:check(g,int(seed))
 g.close();print(C)
