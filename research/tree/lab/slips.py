from metrics import *
import re,ast

def observables(batches):
 for (batch,i,j),o,x,y,v,u,idx,truth,p,goal in steps(batches):
    n,s,t=truth[idx];d=norm(u[idx]-u[-1]);shift=norm(u[-1]-v[-1]);side=1 if p[0]>0 else -1;cx=treetop(x);cy=treetop(y)
    if cx is None or cy is None:continue
    items=look(x,cx,side);before=[z for z,*_ in items if norm(z-p)>.062]; found=look(y,cy,side)
    path=goal-p;dr=path/norm(path)
    new=[z for z,*_ in found if all(norm(z-r)>.058 for r in before) and norm(z-cy)>.210 and norm(z-p-dr*np.clip((z-p)@dr,0,norm(path)))<.125]
    if d>.19 or new:
        print('%s/%s/%d %6s %4d true%s new%s before%s'%(batch,i,j,n,mm(d),mm(u[idx]),mm(new),mm(before)),flush=True)
if __name__=='__main__':observables(sys.argv[1:])
