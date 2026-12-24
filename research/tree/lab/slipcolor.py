from data import *
from checktrack import steps
from agent import mm,look,treetop
from numpy.linalg import norm

def patch(a,p,r=.036):
    z=np.rint((p-XY[0,0])/GRID).astype(int);n=round(r/GRID)
    sl=tuple(slice(max(0,i-n),i+n)for i in z[::-1])
    return a[sl]

def color(a,p):
    rgb=patch(a,p).reshape(-1,3).astype(float)
    return np.percentile(rgb,[25,50,75],axis=0)

for tag,start,x,y,v,u,idx,truth,p,goal in steps(sys.argv[1:]):
    d=norm(u[idx]-u[-1]);shift=norm(u[-1]-v[-1]);side=1 if p[0]>0 else -1;cx=treetop(x);cy=treetop(y)
    if cx is None or cy is None:continue
    items=look(x,cx,side);before=[z for z,*_ in items if norm(z-p)>.062]; found=look(y,cy,side)
    path=goal-p;dr=path/norm(path)
    new=[z for z,*_ in found if all(norm(z-r)>.058 for r in before) and norm(z-cy)>.210 and norm(z-p-dr*np.clip((z-p)@dr,0,norm(path)))<.125]
    if d>.19 or new:
        a=View(x,'wrist').top();b=View(y,'wrist').top();c=color(a,p);delta=cv.absdiff(a,b).max(2)>22
        for z in new:
            h=color(b,z);print('%s/%s/%d %6s %4d true%s new%s change%d diff%.1f col%s=>%s err%d'%(*tag,truth[idx][0],mm(d),mm(u[idx]),mm(z),round(100*patch(delta,z).mean()),np.mean(abs(c-h)),c[1].astype(int).tolist(),h[1].astype(int).tolist(),mm(norm(u[idx]-z))),flush=True)
