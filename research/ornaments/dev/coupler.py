from motion import *
from magnets import direction,slant,sites
import time
AZ=np.arctan2(-TABLE[2,1],-TABLE[2,0])+np.pi
AZ=np.arctan2(TABLE[2,1],TABLE[2,0])


def pickups(q0,p,a,span):
    rad=p[2];w=2*rad;v=min(.14,w+max(.021,2*span+.012));g=offset(w)+Z*.017
    b,f=np.array([(b,f) for b in [72,66,79,61,86,54,93] for f in [1,-1]]).T
    alpha=np.pi-np.deg2rad(b)[:,None]-slant(rad);d=direction(a)
    R=grasp(f[:,None]*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d)
    st=p-R@g
    pos=st[:,None]+np.array([.13,.052,.018,0])[:,None]*Z
    Q=ik(pos.reshape(-1,3),np.repeat(R,4,0)).reshape(-1,4,6)
    for i in np.flatnonzero(valid(Q).all(1)):
        q=Q[i]
        if blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(q0,v,q[0],v):continue
        yield b[i],f[i],q,v,g


def docks(top,cups,opts,w,g):
    if not opts or not cups:return
    cand=[]
    for j,(b,f,q,v,_) in enumerate(opts):
        for cup,c in cups:
            phi=np.arctan2(*(cup-top)[1::-1]);
            if np.cos(phi)<-.78:continue
            for da in [0,-15,15,-30,30,-44,44,-53,53]:
                cost=abs(da)*.025+abs(b-70)*.035-.18*min(c,2)-.5*cup[2]
                cand.append((cost, *cup,b,phi+np.deg2rad(da),f,j))
    if not cand:return
    cost,x,y,z,b,d,f,k=np.array(cand).T
    beta=np.deg2rad(b)[:,None]; u=direction(d)
    R=grasp(-f[:,None]*np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    cups=np.stack([x,y,z],1);end=cups-R@g-Z*(w/2+.0084)
    pos=np.vstack([end,end+u*.125])
    Q=ik(pos,np.vstack([R,R])).reshape(2,-1,6)
    good=valid(Q).all(0)
    dist=np.max(abs(np.array([o[2][0] for o in opts])[k.astype(int)]-Q[1]),axis=1)
    cost+=dist*.56+.15*np.max(abs(Q[:,:,5]-np.pi),axis=0)
    count=0
    for i in np.argsort(cost):
        if not good[i]:continue
        j=int(k[i]);start=opts[j][2][0];q,h=Q[:,i]
        count+=1
        if blocked(q,w,q,w+.022) or blocked(h,w+.022,q,w+.022) or blocked(start,w,h,w):continue
        yield (j,cups[i],u[i],R[i],count)


def route(q0,p,a,span,top,cups):
    opts=list(pickups(q0,p,a,span));
    if not opts:return
    g=opts[0][-1];w=2*p[2]
    for j,cup,d,R,n in docks(top,cups,opts,w,g):
        b,f,q,v,_=opts[j];return cup,b,d,R,g,v,q,n

if __name__=="__main__":
 top=np.array([-.27,-.012,.596]); cups=[(p,1.3) for p in sites(top)]
 for w in [.045,.055,.065,.075,.085,.095]:
  for x,y in [[.216,.164],[.35,.2],[.52,.184],[.29,.031],[.199,-.05],[.45,-.08],[.5,-.225],[.235,.219],[.10,.224],[.39,.225]]:
   t=time.monotonic();p=np.array([x,y,w/2]); opts=list(pickups(rest,p,AZ,.025));el=(time.monotonic()-t)*1e3
   plan=route(rest,p,AZ,.025,top,cups)
   print(w,x,y,"pick",[int(b*f) for b,f,*_ in opts],round(el,1),"route",None if plan is None else (plan[0].round(2).tolist(),int(plan[1]),plan[-1]),round((time.monotonic()-t)*1e3-el,1))
