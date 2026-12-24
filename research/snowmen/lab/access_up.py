"""Compare planned insertions, no command generated (external random pose grid)."""
import os,sys,time
from pathlib import Path
S=Path(os.environ['S']); tag=sys.argv[1];sys.path.insert(0,str(S/tag))
import arm,plan,vision,numpy as np
rng=np.random.default_rng(3492);pl=plan.Planner()
for i in range(160):
    f=['scarf','earmuffs','hat','pompom'][i%4]
    src=rng.uniform([-580,-220],[580,220]);dst=rng.uniform([-570,-220],[570,220]);
    if i//4%2==0:dst[(i//8)%2]*=0.1;dst[1-(i//8)%2]=(-1 if i//16%2==0 else 1)*[215,570][i//8%2]
    if np.linalg.norm(src-dst)<125:continue
    base=vision.Part('base',np.r_[dst,24.],np.eye(3),0,1,4)
    p=vision.Part(f,np.r_[src,vision.HEIGHT[f]],arm.rz(rng.uniform(-np.pi,np.pi)),0,1,4)
    start=time.monotonic();mv=pl.plan(p,[p,base],[],base);timep=time.monotonic()-start
    row=[i,f,*src.round(2),*dst.round(2),round(p.yaw/arm.DEG),round(timep,3)]
    if mv:
        t,r,_=arm.fk(mv.q,sweep=True)
        tilt=np.arccos(-r[3,2,2].clip(-1,1))/arm.DEG
        twist=(np.arctan2(mv.r[1,0],mv.r[0,0])-p.yaw)/arm.DEG;twist=(twist+180)%360-180
        row+=[round(tilt),round(twist),round(float(arm.times(mv.q)[-1]),3)]
    print(*row)
