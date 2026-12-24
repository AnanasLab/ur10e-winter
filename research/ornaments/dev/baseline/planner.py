"""Choose grasps and joint-space routes before touching the decoration."""
from motion import *
from vision import direction


def star_plan(q0,p,a,top):
    # The face normal fixes the closing axis, but yaw at the seat is free.
    args=np.array([(a+k*np.pi,b,f,h) for b in [24,33,18,42] for k in [0,1] for f in [1,-1] for h in [1.32,1.88,.94]])
    before,beta,flip,after=args.T
    delta=(after-before+np.pi)%(2*np.pi)-np.pi
    tilt=np.deg2rad(beta)[:,None,None]
    path=np.array([p+Z*h for h in (.18,.070,0,.082,.22)]+[
        [p[0]*.78,.5*p[1]+.06,.53],[.105,.075,.704],[-.045,.04,.80],
        top+[.042,.016,.205],top+.19*Z,top+.158*Z,top+.115*Z,top+.255*Z])
    a=before[:,None]+delta[:,None]*np.array([0]*5+[.23,.56,.82]+[1]*5)
    d=direction(a)
    r=grasp(np.cross(Z,d)*flip[:,None,None],-np.cos(tilt)*Z-np.sin(tilt)*d)
    g=path-r@offset(.030)
    q=ik(g.reshape(-1,3),r.reshape(-1,3,3)).reshape(len(args),-1,6)
    dist=np.abs(np.diff(q,axis=1)).max(-1)
    score=dist.sum(1)+np.abs(q[:,0]-q0).max(1)+abs(beta-27)*.017+.3*abs(delta)
    for i in np.argsort(score):
        u=q[i]
        if not valid(u).all() or dist[i].max()>2.2: continue
        plan=np.vstack((q0,u[:3],u[2],u[3:12],u[11],u[12]))
        widths=[.064]*4+[.029]*10+[.067]*2
        if safe(plan,widths) and not blocked(plan[-1],.067,rest,.067):
            return list(zip(plan[1:],widths[1:]))
