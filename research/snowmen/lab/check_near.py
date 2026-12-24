"""Check the earlier ambiguous standing head with and without the upright hypothesis."""
import os,sys,pathlib
S=pathlib.Path(os.environ['S']); sys.path.insert(0,str(S/'work'))
import arm,plan,vision,agent
from vis import load,np,DEG,Path
root=S/'runs/repeat/122'
for j in sorted(map(lambda p:int(p.name),[k for k in root.glob('*') if k.is_dir()])):
 if j%4 and j<24:continue
 cams,lab=load('repeat/122/'+str(j));f,c,r=lab[2]
 v=(np.arctan2(r[1,0],r[0,0])/DEG)%180
 ps,ex=vision.find(cams);cc=min(ps+ex,key=lambda p:np.linalg.norm(p-c[:2]));center=np.r_[cc,26.]
 a=vision.fit(cams,center);up=vision.fit(cams,center,['earmuffs'],upright=True);d=vision.check(cams,up.f,up.c,up.r) if up else None
 if a and up:
    print(j,np.round(c,1),round(v,1),round(r[2,2],2),a.f,round(a.theta),round(a.err,2),round(up.yaw/DEG%180),round(up.err,2),round(np.linalg.norm(up.c-c),1), d[0].round(1) if d else '-',round(d[1],2) if d else '-')
