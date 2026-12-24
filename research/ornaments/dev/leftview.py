from hang import *
from magnets import *
from rig import extrinsics,profile
from vision import Camera
w=.075;cfg=profile();top=np.array([-.27,-.012,.596]); cups=np.array(list(sites(top)));pts=cups[[9,10,14]];target=pts.mean(0)-.02*Z
n=44000;rng=np.random.default_rng(42)
p=rng.uniform([-.39,.22,.21],[-.07,.473,.46],(n,3))
a=np.deg2rad(rng.uniform([63,67,-180],[113,135,180],(n,3)));beta=a[:,0:1];u=direction(a[:,1]);R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
R=R@Rotation.from_rotvec(a[:,2:]*Z).as_matrix()
q=ik(p,R);ok=valid(q)&(q[:,0]>-.50)&(p[:,0]<-.245)&(q[:,0]<1.16)
print('ok',ok.sum());options=[];C='wrist';o={'images':{C:np.zeros((16,16,3),np.uint8)}}
for j in np.nonzero(ok)[0]:
 v=q[j];o['frames']={C:dict(K=cfg[C]['K'],T_base_camera=extrinsics(v,C),capture=0)};c=Camera(o,C);uv=c.project(np.vstack([pts,pts-.060*Z]));dist=np.linalg.norm(c.o-target)
 if not(uv[:,0].min()>96 and uv[:,0].max()<1184 and uv[:,1].min()>88 and uv[:,1].max()<635):continue
 # fingers likely occlude pixels near x=500:800 y=530-720
 if ((abs(uv[:,0]-660)<190)&(uv[:,1]>465)).any():continue
 score=abs(v[0]-.78)*.2+np.linalg.norm(v-rest)*.03+abs(c.o[0]+.31)*.6+abs(c.o[2]-.29)*2+dist
 options.append((score,j,c.o,uv))
print('goal',len(options)); k=0
for s,j,oc,uv in sorted(options):
 v=q[j].round(2)
 if blocked(rest,w,v,w) or blocked(v,.12,rest,.12):continue
 print(v,'p',p[j].round(2),'camera',oc.round(2),'pixels',uv.round().astype(int).ravel().tolist());k+=1
 if k>5:break
