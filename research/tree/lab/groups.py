from next import *


def choices(gifts,tree,side,occupied,tried):
    groups=[]
    for i,it in enumerate(gifts):
        for c,p,b,r,gen,deg,turn in proposals([it],tree,side,occupied,tried):
            c-=.0038*min(abs(deg-v)for v in (-34,15,66))
            groups.append((i,c,p,b,r,gen,deg,turn))
    if not groups:return
    # Half-table. For every path find the obstacle set at the sources,
    # then the directed conflict graph when earlier moves have freed them.
    src,cost,p,b,r,gen,deg,turn=zip(*groups)
    i=np.array(src);bits=1<<i
    cost=np.asarray(cost);r=np.asarray(r);b=np.array(b)
    M=len(groups)
    xy,d=map(np.stack,zip(*(a(11)for a in gen)))
    lead=norm(xy[:,-1]-b,axis=1)
    obj=xy+lead[:,None,None]*d
    def gap(q,z):
        return np.minimum(norm(obj-q,axis=2).min(1)-r,norm(xy-q,axis=2).min(1)-.036)-z
    at_source=np.stack([gap(v[0],size(v))for v in gifts]).T
    at_source[np.arange(M),i]=.15
    need=(at_source<-.010).astype(int)@(1<<np.arange(len(gifts)))
    # A new obstacle where an earlier gift will finish, only unique slots.
    key,idx,inv=np.unique(deg,return_index=True,return_inverse=True)
    dest=np.stack([gap(q,0) for q in b[idx]])[inv]-r[:,None]
    good=(i[:,None]!=i)&(dest>-.003)
    penalty=np.maximum(.019-dest,0)*5
    ok=np.ones(M,bool);tested={}
    def chain():
        best,saved=0,None
        first=np.flatnonzero((need==0)&ok)
        if not len(first):return []
        c1=cost+3.1*np.maximum(0,.021-at_source.min(1))
        j=first[c1[first].argmin()]
        best,saved=c1[j]-1.,[j]
        m,n=np.nonzero(good[first]&ok&(need[None,:]&~bits[first,None]==0))
        if not len(m):return saved
        m=first[m];c2=c1[m]+.78*cost[n]+penalty[m,n]-1.70
        z=c2.argmin()
        if c2[z]<best:best,saved=c2[z],[m[z],n[z]]
        if len(gifts)<3:return saved
        for k in range(0,len(m),768):
            a,f=m[k:k+768],n[k:k+768]
            allow=good[a]&good[f]&ok&((need&~(bits[a]|bits[f])[:,None])==0)
            if not allow.any():continue
            v,u=np.nonzero(allow)
            c3=c2[k+v]+.65*cost[u]+penalty[a[v],u]+penalty[f[v],u]-.49
            z=c3.argmin()
            if c3[z]<best:best,saved=c3[z],[a[v[z]],f[v[z]],u[z]]
        return saved
    for _ in range(85):
        order=chain()
        if not order:return
        for j in order:
            if j in tested:continue
            tested[j]=yield groups[j]
            if not tested[j]:ok[j]=False;break
        else:
            yield groups[order[0]],tested[order[0]],len(tested),[deg[j]for j in order]
            return


def choose(routes,gifts,tree,side,occupied,tried):
    sel=choices(gifts,tree,side,occupied,tried)
    rec=next(sel,None)
    while rec and len(rec)==8:
        v=next(seek(routes,rec[5],side,tree),None)
        rec=sel.send(v) if v else next(sel,None)
    if rec:
        (_,_,p,goal,radius,path,deg,turn),(opt,way),tested,sequence=rec
        q=wrap(routes,way,side,tree)
        a,b=path(2)[0]
        print('PLAN',mm(p),mm(goal),mm(a),mm(b),opt,'time',round(times(q)[-1],1),'deg',deg,'turn',turn,'after',tested,'order',list(map(int,sequence)),flush=True)
        return q,p,goal,radius
