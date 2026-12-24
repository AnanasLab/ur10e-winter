from data import *
import agent as ag,vision
from checktrack import steps
from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
from numpy.linalg import norm


def inspect(batches):
 stats=[];last=None
 for tag,start,o,y,v,u,idx,truth,source,goal in steps(batches):
    if tag[:2]!=last:
        last=tag[:2];tracks=[];ids=[];base={s:ag.side_map(start,s)for s in (-1,1)}
    side=1 if source[0]>0 else -1;cx=ag.treetop(o);cy=ag.treetop(y)
    if cx is None or cy is None:continue
    items=ag.look(o,cx,side);found=ag.look(y,cy,side)
    if not items:continue
    box=min(items,key=lambda b:norm(source-b[0]));r=ag.size(box)
    text=StringIO()
    with redirect_stdout(text):rev=ag.update(base,y,tracks,cy,cy-cx,goal,r,side,found,source,o)
    ids.append(idx)
    logs=[l for l in text.getvalue().splitlines() if l.startswith(('TRACK','UNKNOWN','RETRY'))]
    for i,k in enumerate(ids):
        new=i==len(ids)-1;prev=goal if new else tracks[i][0]+.5*(cy-cx);known=logs[i].startswith('TRACK');z=rev[i][0] if i<len(rev) else prev
        dist=norm(u[k]-u[-1]);err=norm(z-u[k]);diff=norm(z-prev);mv=norm(u[k]-v[k]);dr=norm(z-cy)
        goalerr=norm(prev-u[k]);side_i=side if new else tracks[i][2];sign=[side_i,1]
        if known:stats.append([new,err,diff,mv,dist,dr,goalerr,*((z-u[k])*sign),*((prev-u[k])*sign),*((prev-cy)*sign)])
        if new and (err>.024 or diff>.018):print('%s/%s/%d %6s %3d r%3d err%3d g%3d d%3d >%3d %s %s => %s actual %s'%(*tag,truth[k][0],ag.mm(dist),ag.mm(dr),ag.mm(err),ag.mm(goalerr),ag.mm(mv),ag.mm(diff),logs[i].split()[0],ag.mm(prev),ag.mm(z),ag.mm(u[k])),flush=True)
    if len(rev)<len(ids):ids.pop()
    tracks=rev
 for new in (1,0):
    a=np.array([s for s in stats if s[0]==new]);print('NEW',new,len(a))
    ang=np.rad2deg(np.arctan2(a[:,-1],a[:,-2]));
    for r in [-70,-25,10,45,80]:
        j=(ang>=r)&(ang<r+35)
        if not j.any():continue
        print(r,'n',j.sum(),'med error and bias',np.round(np.median(a[j][:,[1,7,8,6,9,10]],axis=0)*1e3,1))
    for w in [0,.5,.75,1,1.35]:
        xy=a[:,7:9]*w+a[:,9:11]*(1-w);bias=np.median(xy,axis=0)
        print(w,np.round(1e3*bias,1),np.round(np.percentile(norm(xy,axis=1)*1e3,[50,75,90]),1),np.round(np.percentile(norm(xy-bias,axis=1)*1e3,[50,75,90]),1))
if __name__=='__main__':inspect(sys.argv[1:])
