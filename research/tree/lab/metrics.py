from data import *
from agent import mm, norm, look, size
from pairs import obs
from checktrack import steps
from collections import Counter

def travel(batches,verbose=1):
 stats=[];all=[]
 for (batch,i,j),o,x,y,v,u,idx,truth,p,goal in steps(batches):
    n,s,t=truth[idx];d=norm(u[idx]-u[-1]);shift=norm(u[-1]-v[-1]);side=1 if p[0]>0 else -1;cx=treetop(x);cy=treetop(y)
    if cx is None:continue
    items=look(x,cx,side)
    if not items:continue
    box=min(items,key=lambda b:norm(p-b[0]));a=box[1];r=size(box);fill=box[3]*4.e-6/a.prod()
    err=norm(p-v[idx]);mv=norm(u[idx]-goal)
    dr=norm(u[:-1]-u[-1],axis=1);before=norm(v[:-1]-v[-1],axis=1);dx=norm(u[:-1]-v[:-1],axis=1);dx[idx]=0
    prev=int(((before<=.15)&(dr>.15)).sum());new=int(((before>.15)&(dr<=.15)).sum());cnt=int((dr<=.15).sum())
    news=0 if cy is None else min([norm(u[idx]-z)for z,*_ in look(y,cy,side)]+[1])
    if verbose and (verbose==2 or d>.15 or shift>.01 or prev or dx.max()>.02):
        print('%s/%s/%d %6s %3d x%3d :%3d x%3d f%2d @%3d mis%3d r%3d tree%2d other%3d saw%4d => %d (%+d)'%(batch,i,j,n,*mm(s[:2]),*mm(a),int(fill*100),mm(err),mm(mv),mm(d),mm(shift),mm(dx.max()),mm(news),cnt,new-prev),flush=True)
    all.append((d<=.15, d>.15 and d<.190, new-prev,shift>.012,prev,n,mm(shift)))
 print('paths',len(all),'scored,near,net,movedTree,lost',np.array([a[:5]for a in all]).sum(0),'maxShift',max([a[-1] for a in all]+[0]))
 print('forms',sorted(Counter([a[-2] for a in all]).items()),'missed',Counter([a[-2]for a in all if not a[0]]))
if __name__=='__main__':travel(sys.argv[1:])
