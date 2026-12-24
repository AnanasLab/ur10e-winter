from capture import *
from sorbonne_control.tasks import make
from scipy.spatial.transform import Rotation
with Env(engine="isaac",quality="off") as e:
 for d in [70,95,45]:
  for side in [0,2,4]:
    for h in [1.4,2.4,3.1]:
     task=make("ornaments",143,count=10,extra=2,diameter=d)
     ss=task.specs;balls=[s for s in ss if s["form"]=="ornament"];mounts=[s for s in ss if s["form"]=="hanger"]
     for i,(ball,cup) in enumerate(zip(balls,mounts)):
        t=np.array(cup["pose"]); t[:3,:3]=t[:3,:3]@Rotation.from_euler("y",i*2,degrees=True).as_matrix();t[:3,3]-=t[:3,2]*(d/2000+.00788)-np.array([0,side,-h])*.001;ball["pose"]=t.tolist()
     e.reset(ss); task.attach(e);e.advance(50);pt=task.finish(e);print(d,side,h,"".join("." if b["name"] not in pt["reasons"] else "x" for b in balls),flush=True);e.scene.monitor=None
