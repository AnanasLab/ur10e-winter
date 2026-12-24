from hang import *
from magnets import *
from rig import extrinsics,profile
from vision import Camera
w=.075;g=offset(w)+Z*.017; eye=cap(w,73,g); cfg=profile();C="shoulder_down"; o={"images":{C:np.zeros((16,16,3),np.uint8)}}
for m in [[1.55,-1.17,1.65,.37,2.55,.78],[1.5,-1.33,1.75,.65,2.3,.55],[1.58,-1.32,1.82,.38,2.3,.84],[1.48,-1.39,1.93,.48,2.18,.92],[1.68,-1.18,1.66,.25,2.7,.67], [1.73,-1.16,1.63,.37,2.75,.84]]:
 q=np.array(m);f=fk(q)[0][0];o["frames"]={C:dict(K=cfg[C]["K"],T_base_camera=extrinsics(q,C),capture=0)};c=Camera(o,C);p=f@np.r_[g,1]; side=f[:,:3].T@(c.o-p);side/=np.linalg.norm(side);cp=f@np.r_[eye,1]
 print("Q",q,blocked(q,w,q,w),"base",p.round(2),"axis",f[:,2].round(2),"view",side.round(2),"angle",round(side@(eye-g)/np.linalg.norm(eye-g),2),"uv",c.project(cp).round(),"size",round(c.K[0,0]*.0132/np.linalg.norm(c.o-cp)))
