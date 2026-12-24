from hang import *
from magnets import sites
w=.062;v=w+.025;g=offset(w)+Z*.017;eye=cap(w,73,g);top=np.array([-.27,-.012,.596]); cups=list(sites(top))
A=np.array([.88,-1.62,2.25,.62,.97,2.4]);B=np.array([.78,-1.6,2.25,.76,.35,1.71])
for m in [A,B,rest,INSPECT]:print('q',m.round(2),fk(m)[0][0,:,3].round(2),[blocked(m,v,z,v) for z in [A,B,rest,INSPECT]])
for j in [2,3,4,8,9,10,11,13,14,15]:
 cup=cups[j];phi=int(np.degrees(np.arctan2(*(cup-top)[1::-1])))
 for yaw in range(80,131,5):
    if abs(yaw-phi)>63:continue
    b=69;beta=np.deg2rad(b);u=direction(np.deg2rad(yaw));R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    goal=cup-R@eye-Z*.00075; q,h=ik(np.vstack([goal,goal+u*.125]),R)
    if not valid(np.array([q,h])).all():continue
    if blocked(q,w,q,v) or blocked(h,v,q,v):continue
    t=blocked(A,v,h,v);s=blocked(B,v,h,v)
    print(j,phi,yaw,h.round(2),'A',t,'B',s)
