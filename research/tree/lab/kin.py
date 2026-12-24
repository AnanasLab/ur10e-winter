import numpy as np
from motion import TABLE, fk, INV, tool, AXES, LOW,HIGH, LINKS
from numpy.linalg import norm


def guess(p,r):
    # Nominal UR10e: elbow up, positive fifth joint, measured angular chart.
    z=r[:,:,2]
    w=p-.3555*z
    a=np.arctan2(-w[:,1],-w[:,0])-np.arcsin(.174/np.maximum(np.hypot(*w[:,:2].T),.174))
    u,v=-np.cos(a),-np.sin(a)
    t=np.arctan2(-z[:,2],u*z[:,0]+v*z[:,1])
    e=np.arccos(np.clip(u*z[:,1]-v*z[:,0],-1,1))
    axis=np.column_stack((-u*np.sin(t),-v*np.sin(t),-np.cos(t)))
    x,y,_=np.einsum('ijk,ij->ki',r,-axis)
    f=np.arctan2(x,y)
    X=u*w[:,0]+v*w[:,1]+.1206*np.sin(t)
    Y=.181-w[:,2]-.1206*np.cos(t)
    L,M=.6126,.5715
    c=np.arccos(np.clip((X*X+Y*Y-L*L-M*M)/(2*L*M),-.999,.999))
    b=np.arctan2(Y,X)-np.arctan2(M*np.sin(c),L+M*np.cos(c))
    return np.column_stack((a,b,c,t-b-c,e,f))


def ik(points,rot):
    points=np.atleast_2d(points)
    pos=points@TABLE[:3,:3].T+TABLE[:3,3]
    R=np.broadcast_to(TABLE[:3,:3]@rot,(len(pos),3,3))
    q=guess(pos,R)
    # Correct link tolerances with the calibrated geometric Jacobian.
    for _ in range(4):
        links=fk(q,0)
        t=links['tcp']
        v=np.cross(t[:,:3,:3],R,axis=1).sum(2)*.5
        err=np.column_stack((pos-t[:,:3,3],v))
        if abs(err).max()<2e-6 or _==3:break
        a=np.stack([links[k[0]] for k in LINKS[1:7]],1)
        w=(a[:,:,:3,:3]@AXES[:,:,None])[...,0]
        jt=np.concatenate((np.cross(w,t[:,None,:3,3]-a[:,:,:3,3]),w),2)
        dq=np.linalg.solve(jt.transpose(0,2,1)@jt+.000002*np.eye(6),err[:,:,None])
        q+=np.clip((jt@dq)[...,0],-.15,.15)
    q[:,5] %= 2*np.pi
    ok=(abs(err).max(1)<.00015)&(q>=LOW).all(1)&(q<=HIGH).all(1)
    return q,ok

if __name__=='__main__':
 import motion,time
 for s in (-1,1):
    q=motion.perch(s);t=(INV@fk(q,0)['tcp'])[0];print(q,ik(t[:3,3],t[:3,:3]))
    n=1600;rng=np.random.default_rng(s+1);p=rng.uniform([.13,-.23,.02],[.64,.24,.25],(n,3))*[s,1,1]
    y=rng.uniform(-1.3,1.3,n);r=np.stack([tool([-s*np.cos(a),-np.sin(a)],b,f)for a,b,f in zip(y,rng.uniform(-.61,.91,n),rng.choice([-1,1],n))])
    t=time.time();a,ok=ik(p,r);print('new',ok.sum(),time.time()-t);t=time.time();b,old=motion.ik(p,r);print('old',old.sum(),time.time()-t);e=np.linalg.norm(a-b,axis=1);print('overlap',sum(ok&old),np.percentile(e[ok&old],[50,99,100]));
    for i in np.flatnonzero(old&~ok)[:3]:print('miss',a[i].round(3),b[i].round(3))
