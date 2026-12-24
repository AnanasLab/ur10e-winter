from est import *
import ast,re,collections

def leftover(lines,g):
    p=occ=side=None
    for s in lines:
        if s.startswith('seed '):
            seed=int(s.split()[1]);o,t=load(seed,('left','right'));tree=treetop(o);side=-1
            seen=[];goals=[];occ=[]
        if s.startswith('PLAN '):
            pos,b,*_=[np.array(ast.literal_eval(k))*.001 for k in re.findall(r'\[[^\]]+\]',s)]
            fits=look(scan(seed,side,o),tree,side);r=size(min(fits,key=lambda v:norm(pos-v[0])))
            seen.append(pos);goals.append(b);occ.append((b,r))
        if not s.startswith('left '):continue
        fits=look(scan(seed,side,o),tree,side)
        for k,d,v in t[:-1]:
            p=v[:2,3]
            if p[0]*side<0 or min([norm(z-p)for z in seen]+[1])<.03:continue
            item=min(fits,key=lambda v:norm(p-v[0]),default=None)
            if item is None or norm(p-item[0])>.03:
                yield seed,k,mm(p),mm(d[:2]),'vision',0,0,[];continue
            others=[(v[0],size(v))for v in fits if norm(v[0]-item[0])>.06 and min([norm(v[0]-a)for a in seen]+[1])>.06]
            def find(block):
                opts=sorted(list(proposals([item],tree,side,block,[])),key=lambda a:a[1]); n=len(opts)
                for i,(_,c,x,b,r,gen,deg,turn)in enumerate(opts):
                    if next(seek(g,gen,side,tree),None):return n,i+1
                return n,0
            n,j=find(occ+others)
            angles=[round(np.rad2deg(np.arctan2(y-tree[1],(x-tree[0])*side)))for x,y in goals if side*(x-tree[0])>0]
            if j:category='search'
            else:
                m,h=find(occ)
                if h:category='obstacle'
                else:
                    l,f=find([])
                    if f:category='slot'
                    elif l:category='reach'
                    else:category='wall'
                    n=m;j=l
            yield seed,k,mm(p),mm(d[:2]),category,n,j,angles
        side=1

if __name__=='__main__':
 g=Routes();cat=collections.Counter();t0=perf_counter()
 for seed,k,p,d,r,m,n,a in leftover((T/'runs'/(sys.argv[1]+'.log')).read_text().splitlines(),g):
    cat[r]+=1
    print(f'{r:10} {seed:4} {k:7} {str(p):14} {str(d):12} {m:3} {n:3} {a}',flush=True)
 print('total',cat,round(perf_counter()-t0,2));g.close()
