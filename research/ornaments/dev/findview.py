from hang import *
from magnets import *
from rig import extrinsics,profile
from vision import Camera
w=.075; g=offset(w)+Z*.017; eye=cap(w,73,g); cfg=profile();C="shoulder_down"; o={"images":{C:np.zeros((16,16,3),np.uint8)}}
N=22000
x,y,z,b,d=np.random.default_rng(42).uniform([-.035,.045,.30,51,-28],[.235,.31,.59,115,125],(N,5)).T
beta=np.deg2rad(b)[:,None];u=direction(np.deg2rad(d));R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u);ps=np.c_[x,y,z];end=ps-R@g
q=ik(end,R);A=np.array([1.76,-.57,1.25,1.81,1.49,.07]);B=np.array([1.55,-1.17,1.65,.37,2.55,.78]);F=np.array([.15,-1.23,2.26,1.2,.37,4.02])
opts=[]
for j in np.nonzero(valid(q)&(q[:,5]<1.9))[0]:
 v=q[j];p=ps[j]; o["frames"]={C:dict(K=cfg[C]["K"],T_base_camera=extrinsics(v,C),capture=0)};c=Camera(o,C); side=R[j].T@(c.o-p);dist=np.linalg.norm(side);side/=dist;cp=p+R[j]@(eye-g);uv=c.project(cp)
 if not(250<uv[0]<1700 and 160<uv[1]<920) or side[2]<-.75 or abs(side[0])>.68:continue
 score=side@(eye-g)/np.linalg.norm(eye-g)-.7*abs(side[0])-.8*dist-.1*np.linalg.norm(v-B)-.04*np.linalg.norm(v-A)
 opts.append((score,j,side,uv,dist))
print("count",len(opts));k=0
for s,j,side,uv,dist in sorted(opts,reverse=True):
 v=q[j].round(2)
 if blocked(A,w,v,w) or blocked(v,w,B,w) or blocked(v,w,rest,w):continue
 print(v,ps[j].round(2),side.round(2),uv.round(),round(dist,2),round(d[j]),round(b[j]),blocked(v,w,F,w));k+=1
 if k>11:break
