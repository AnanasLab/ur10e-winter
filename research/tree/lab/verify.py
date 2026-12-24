from data import *
import agent as ag,vision
from checktrack import steps
from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
from numpy.linalg import norm


def verify(batches):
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
    with redirect_stdout(text):
        if 'previous' in ag.update.__code__.co_varnames:rev=ag.update(base,y,tracks,cy,cy-cx,goal,r,side,found,source,o)
        else:rev=ag.update(base,y,tracks,cy,cy-cx,goal,r,side,found,source)
    ids.append(idx)
    logs=[l for l in text.getvalue().splitlines() if l.startswith(('TRACK','UNKNOWN','RETRY'))]
    for i,k in enumerate(ids):
        new=i==len(ids)-1;prev=goal if new else tracks[i][0];known=logs[i].startswith('TRACK');z=rev[i][0] if i<len(rev) else prev
        dist=norm(u[k]-u[-1]);err=norm(z-u[k]);diff=norm(z-prev);mv=norm(u[k]-v[k]);dr=norm(z-cy)
        stats.append([new,known,err,diff,mv,dist,dr])
        if (new or err>.025 or mv>.012 or diff>.018):print('%s/%s/%d %s %6s %3d r%3d err%3d d%3d >%3d %s %s'%(*tag,'N' if new else 'P',truth[k][0],ag.mm(dist),ag.mm(dr),ag.mm(err),ag.mm(mv),ag.mm(diff),logs[i].split()[0],ag.mm(prev)),flush=True)
    if len(rev)<len(ids):ids.pop()
    tracks=rev
 for new in (1,0):
    a=np.array([s for s in stats if s[0]==new]);known=a[:,1].astype(bool);print('new',new,'confirmed',known.sum(),len(a),'err p50/80/90/max',np.percentile(a[known,2]*1000,[50,80,90,100]).round(1),'fp',sum(known&(a[:,2]>.036)),'wrong IN/OUT',sum(known&(a[:,5]>.150)&(a[:,6]<.134)),sum(known&(a[:,5]<=.15)&(a[:,6]>.166)))
    if not new:print('moved by 15mm>',sum((a[:,3]>.015)&(a[:,4]>.015)),sum(a[:,4]>.015),'false',sum((a[:,3]>.015)&(a[:,4]<.005)))
if __name__=='__main__':verify(sys.argv[1:])
