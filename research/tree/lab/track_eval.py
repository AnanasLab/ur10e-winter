from records import *
import gzip

def samples():
    with gzip.open(T/'lab'/'tracks.pkl.gz','rb') as f:
        while True:
            try:t=pickle.load(f)
            except EOFError:return
            yield t

def metric(fn,events,verbose=False):
 stats=[];last=None
 for tag,cx,cy,side,goal,r,slip,masks,v,u,idx,name in events:
    if tag[:2]!=last:
        last=tag[:2];tracks=[];ids=[]
    rev=fn(masks,tracks,cy,cy-cx,goal,r,side,slip)
    if len(rev)>len(ids):ids.append(idx)
    for i,k in enumerate(ids):
        x,_,s,known=rev[i];new=i==len(tracks);prev=goal if new else tracks[i][0];z=x
        dist=norm(u[k]-u[-1]);err=norm(z-u[k]);diff=norm(z-prev);mv=norm(u[k]-v[k]);dr=norm(z-cy)
        stats.append([new,known,err,diff,mv,dist,dr])
        if verbose and (new or err>.025 or mv>.012 or diff>.018):print('%s/%s/%d %s %d true %s r%3d guess %s r%3d err%3d d%3d >%3d %s %s'%(*tag,'N' if new else 'P',k,ag.mm(u[k]),ag.mm(dist),ag.mm(z),ag.mm(dr),ag.mm(err),ag.mm(mv),ag.mm(diff),'TRACK' if known else 'UNKNOWN',ag.mm(prev)),flush=True)
    tracks=rev
 for new in (1,0):
    a=np.array([s for s in stats if s[0]==new]);known=a[:,1].astype(bool);print('n' if new else 'old','known',known.sum(),len(a),'err p50/80/90/max',np.percentile(a[known,2]*1000,[50,80,90,100]).round(1),'fp',sum(known&(a[:,2]>.036)),'wrong IN/OUT',sum(known&(a[:,5]>.150)&(a[:,6]<.134)),sum(known&(a[:,5]<=.15)&(a[:,6]>.166)),end='; ')
    if not new:print('moved by 15mm>',sum((a[:,3]>.015)&(a[:,4]>.015)),sum(a[:,4]>.015),'false',sum((a[:,3]>.015)&(a[:,4]<.005)))


def track(masks,tracks,tree,shift,goal,radius,side,slip,zoom=.036,t=.25,x0=0.,ratio=.55,old_weight=.7):
    revised = []
    for i,(p,r,s,known) in enumerate(tracks + [(goal,radius,side,True)]):
        last=i==len(tracks)
        if last and slip is not None:break
        base,step,diff=masks[s];base=base.astype('f')
        guess=p if last else p+shift*.5
        offset=np.array([s,-.26])*x0
        if last:
            mask=(1-t)*base+t*step.astype('f')
            x=locate(mask,guess-offset,r,revised,zoom)
            if x is not None:x=ratio*(x+offset)+(1-ratio)*guess-[0,.003]
        elif patch(diff,p,r).mean()<.27:
            x=p if known else None;guess=p
        else:
            x=locate(base,guess-offset,r,revised,zoom) if known else None
            if x is not None:x=old_weight*(x+offset)+(1-old_weight)*guess
        revised.append((guess if x is None else x,r,s,x is not None))
    return revised

if __name__=='__main__':
 import functools
 cases=list(samples());print('count',len(cases))
 metric(track,cases)
 for zoom in (.042,.065):
    for t in (.5,.85):
        for x0 in (.009,.017):
            print('bias',zoom,t,x0,end=' ');metric(functools.partial(track,zoom=zoom,t=t,x0=x0,ratio=.83),cases)
