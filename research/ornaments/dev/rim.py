"""Clearance to the back wall for loaded far-side approaches."""
from hang import *
from magnets import sites, in_hand
from data import read
from vision import cameras
import collections

def first(g):
    try:
        while True:next(g)
    except StopIteration as e:return e.value


def rim(Q, g, w):
    q=np.array(Q)
    f=fk(np.linspace(q[:-1],q[1:],33).reshape(-1,6))[0]
    p=f[:,:,:3]@g+f[:,:,3]
    return (np.min(np.hypot(np.maximum(0,.307-p[:,1]),np.maximum(0,p[:,2]-.208)))-w/2)*1000


def compare(k,w,b=73,x=-.272,eye=None,verbose=False):
    g=offset(w)+Z*.017
    top=np.array([x,-.012,.596]);cup=list(sites(top))[k]
    if eye is None:eye=cap(w,b,g)
    ss=first(contact(INSPECT,[(cup,1.3)],top,w,eye));
    if ss is None:return 'no original'
    _,bridge,path=ss
    a=rim([NORTH,*path[:4]],g,w)
    if verbose:print('orig',k,w,(1000*(fk(path[:3])[0][:,:,:3]@g+fk(path[:3])[0][:,:,3])).round(1).ravel(), round(a,1))
    variants=[(.050,.021),(.038,.012),(.030,.008),(.023,.002),(.065,.03)]
    res=[]
    for h1,h2 in variants:
        T=fk(path[:2])[0];up=ik(T[:,:,3]+np.array([h1,h2])[:,None]*Z,T[:,:,:3]); h,l=up
        if not valid(up).all():res.append('bad ik');continue
        q=[NORTH,*up,path[2]]
        err=next((issue for i in range(len(q)-1) if (issue:=blocked(q[i],w,q[i+1],w))),None)
        res.append(err if err else round(float(rim(q,g,w)),1))
    return [round(float(a),1),*res]
if __name__=='__main__':
    for k in [9,10,11,14,15]:
        for w in [.045,.055,.065,.075,.085,.095]:
            v=compare(k,w)
            print(k,w,v)
    o,R,(k,w,b,cup,tcp)=read('holly-30-2-seen');g=offset(w)+Z*.017
    eye=in_hand(cameras(o),tcp,g,cap(w,b,g))
    print('30',compare(9, w, x=-.275,eye=eye,verbose=True))
