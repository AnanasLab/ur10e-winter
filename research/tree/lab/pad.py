from metrics import *
import re, ast

def data(batches):
 for (batch,i,j),o,x,y,v,u,idx,truth,p,goal in steps(batches):
    n,s,t=truth[idx];d=norm(u[idx]-u[-1]);shift=norm(u[-1]-v[-1]);side=1 if p[0]>0 else -1;cx=treetop(x);cy=treetop(y)
    if cx is None:continue
    items=look(x,cx,side)
    if not items:continue
    box=min(items,key=lambda b:norm(p-b[0]));a=box[1];r=size(box);fill=box[3]*4.e-6/a.prod()
    err=norm(p-v[idx]);mv=norm(u[idx]-goal)
    lines=(T/'runs'/(batch+'.log')).read_text().split('SEED '+i+' ')[-1].split('SEED')[0].splitlines();k=0
    for line in lines:
        if line.startswith(('SCAN','PLAN')):k+=1
        if k==j and line.startswith('PLAN'):break
    _,_,start,end,*_=[np.array(ast.literal_eval(k))*.001 for k in re.findall(r'\[[^\]]+\]',line)]
    lead=norm(end-goal);delta=(goal-end)/lead;lat=np.array([-delta[1],delta[0]])
    approach0=(p-start)/norm(p-start);theta=np.deg2rad(box[2]);axis=np.array([np.cos(theta),np.sin(theta)])
    w=abs(approach0@axis);proj=.5*(w*a[0]+np.sqrt(1-w*w)*a[1]);short=min(a);long=max(a)
    act=(u[idx]-end)@delta;drift=(u[idx]-end)@lat
    yield batch,i,j,n,s,a,fill,w,proj,short,long,err,lead,act,drift,shift,d,(cx-goal)@delta/.133,box,t,p,goal,u,idx
if __name__=='__main__':
 out=[]
 for batch,i,j,n,s,a,fill,w,proj,short,long,err,lead,act,drift,shift,d,approach,*_ in data(sys.argv[1:]):
    out.append('%6s %4s/%d %3d x%3d :%3d x%3d f%2d @%2d p%3d L%2d >%3d lat%4d tr%2d r%3d a%3d'%(n,i,j,*mm(sorted(s[:2])),mm(short),mm(long),int(fill*100),mm(err),mm(proj),mm(lead),mm(act),mm(drift),mm(shift),mm(d),round(approach*100)))
 for t in sorted(out):print(t)
