from est import *
import re,ast,math

def cases(categories=('reach','wall','obstacle')):
    for line in (T/'runs'/'left5.log').read_text().splitlines():
        if line.split()[0] not in categories:continue
        seed=int(line.split()[1]);p=np.array(ast.literal_eval(re.findall(r'\[[^\]]+\]',line)[0]))*.001
        side=int(np.sign(p[0]));o,tr=load(seed,('left','right'));t=treetop(o);gifts=look(scan(seed,side,o),t,side)
        if gifts: yield seed,min(gifts,key=lambda a:norm(p-a[0])),side,t

def reason(g,gen,side,t):
    (a,b),(d0,d1)=gen(2);s=slopes(a,d0,side,False);e=slopes(b,d1,side,True)
    n=np.tile(s,(2,1));m=np.tile(e,(2,1));p,r=poses(a,d0,*n.T,np.repeat([1,-1],len(s)));v,w=poses(b,d1,*m.T,np.repeat([1,-1],len(e)))
    q,ok=ik(np.vstack((p+[0,0,.135],p,v)),np.vstack((r,r,w)))
    ids=np.flatnonzero(ok[len(p):len(p)*2]);starts=set();lbl=[];ends=set()
    for j in np.flatnonzero(ok[len(p)*2:]):
        z=q[len(p)*2+j]
        if not g.obstructed(z) and clear(z[None],t)>.006:ends.add(j//len(e))
    for i in ids:
        k=i//len(s)
        if k in starts:continue
        z=q[i+len(p)];ex=g.obstructed(z)
        if not ex:
            if not ok[i]:ex='aboveIK'
            else:
                path=np.vstack((g.look[side],q[i],z));ex=g.fail(path[::-1]);
                if ex:ex='via'+ex.split(' / ')[0][:4]
                elif clear(path,t)<.006:ex='tree'
                else:starts.add(k)
        else:ex=ex.split(' / ')[0][:8]
        if ex:lbl.append(ex)
    if not starts:return Counter(lbl).most_common(1)[0][0] if lbl else 'IK'
    if not ends:return 'end'
    if not ends&starts:return 'flip'
    return 'path'

if __name__=='__main__':
 g=Routes();cnt=Counter();start=perf_counter()
 for seed,item,side,t in cases(('reach','wall')):
    n=Counter();opt=list(proposals([item],t,side,[],[]))
    for c,x,b,r,a,k,u in opt[::max(1,len(opt)//21)]:n[reason(g,a,side,t)]+=1
    p=item[0];cat='base' if p[1]>.145 and abs(p[0])<.2 else 'edge'if abs(p[0])>.525 else 'inner';cnt[cat]+=1
    print(seed,mm(t),mm(p),mm(item[1]),cat,len(opt),dict(n),flush=True)
 print(cnt,perf_counter()-start);g.close()
