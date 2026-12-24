"""Validate the additional upright hypothesis on real Isaac frames, avoiding duplicates."""
import os,sys,pathlib
S=pathlib.Path(os.environ['S']); sys.path.insert(0,str(S/'work'))
import arm,plan,vision,agent
from vis import load,np,DEG,Path
import collections
count=collections.Counter(); examples={}
for tag in [str(j) for j in range(16)]+['repeat/122/0','repeat/104/0']+[str(l.parent.relative_to(S/'runs')) for s in 'bcd' for l in sorted((S/'runs'/s).glob('*/*/label.npz')) if int(l.parent.name)%7==0]:
 cams,lab=load(tag); ps,ex=vision.find(cams)
 for i,(f,c,r) in enumerate(lab):
    if f not in vision.KEYS[2:] or c[2]>57:continue
    cc=min(ps+ex,key=lambda p:np.linalg.norm(p-c[:2]));center=np.r_[cc,26.]
    if np.linalg.norm(cc-c[:2])>30:continue
    a=vision.fit(cams,center)
    if not a or a.f not in vision.KEYS[2:] or a.n<2:continue
    up=vision.fit(cams,center,[a.f],upright=True);d=vision.check(cams,up.f,up.c,up.r) if up else None
    if not up:continue
    error=up.err-a.err; upright=r[2,2]>.999;ver=bool(d and np.linalg.norm(d[0])<2.4 and d[1]>.82 and error<.35)
    count['all',upright,a.up]+=1
    if not a.up:
        count['test',upright,ver]+=1
        if upright or ver:
            print('change',tag,i,f,round(r[2,2],2),a.f,round(a.theta),round(a.err,2),round(error,2),round(np.linalg.norm(up.c-c),1), d[0].round(1) if d else '-',round(d[1],2) if d else '-',ver)
print(count)
