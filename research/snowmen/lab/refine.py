from staged import *
from agent import Builder
from vision import *

def cases(tags):
 for i in range(16):
    cams,lab=load(i); ps=Builder(None).scan(cams)
    for p in ps:
        f,c,r=min(lab,key=lambda t:np.linalg.norm(t[1]-p.c))
        if p.up and p.f==f and r[2,2]>.9999:yield str(i),cams,f,c,r,p
 for x,cams,f,c,r,goal,center in data(tags):
    if r[2,2]<.9999:continue
    p=fit(cams,center); a=fit(cams,goal,[f],upright=True)
    if not p or not p.up or p.f!=f:p=a
    if p and np.linalg.norm(p.xy-c[:2])<5:yield x,cams,f,c,r,p

def study(tags):
 rows=[]
 for x,cams,f,c,r,p in cases(tags):
    a=(p.yaw-np.arctan2(r[1,0],r[0,0]))/DEG;da=abs((a+90)%180-90)
    d=check(cams,f,p.c,p.r);dx=p.xy-c[:2];before=np.linalg.norm(dx);
    q=np.zeros(3) if d is None else d[0];conf=0 if d is None else d[1];after=np.linalg.norm(dx+q[:2]);
    if before>1.3 or after>1.5 or (f in KEYS[2:] and da>16):print(x,f,round(float(da)),p,'d',dx.round(2),'q',q.round(2),'conf',round(float(conf),2),'err',round(float(before),2),round(float(after),2))
    rows.append((x,f,da,dx,q,conf,p.err))
 for f in KEYS:
    g=[o for o in rows if o[1]==f];print(f,len(g));
    for df in [0,.5,1.]:
        err=[np.linalg.norm(dx+df*q[:2]) for x,_,a,dx,q,s,e in g];print('d',df,np.round(np.percentile(err,[50,90,100]),2),sum(z>1.2 for z in err))
if __name__=='__main__':study(sys.argv[1:])
