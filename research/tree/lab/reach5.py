from est import *
import math

def check(g,gen,side,t,verbose=False):
 (a,b),(d0,d1)=gen(2);s=slopes(a,d0,side,False);e=slopes(b,d1,side,True)
 if verbose:print('a',mm(a),'b',mm(b),'d0',mm(d0),'d1',mm(d1))
 n=np.tile(s,(2,1));m=np.tile(e,(2,1));p,r=poses(a,d0,*n.T,np.repeat([1,-1],len(s)));v,w=poses(b,d1,*m.T,np.repeat([1,-1],len(e)))
 q,ok=ik(np.vstack((p+[0,0,.135],p,v)),np.vstack((r,r,w)))
 start=Counter();end=Counter();ear=[];endlist=[];data=[]
 for i in np.flatnonzero(ok[len(p):len(p)*2]):
    z=q[i+len(p)];ex=g.fail([z,z]);label=str(ex)
    if not ex:
        if not ok[i]:label='airIK'
        else:
            path=np.vstack((g.look[side],q[i],z));issue=g.fail(path)
            if issue:label='enter:'+issue
            elif clear(path,t)<.006:label='tree'
            else:ear.append(i//len(s));label='V'
    data.append((label,i))
    start[label]+=1
 if verbose:print('  start',start.most_common(5),[tuple(np.round(n[i],3))for label,i in data if label=='V'][:6])
 for i in np.flatnonzero(ok[len(p)*2:]):
    z=q[len(p)*2+i];ex=g.fail([z,z]);label=str(ex)
    if not ex:
        if clear(z[None],t)<.006:label='tree'
        else:endlist.append(i//len(e));label='V'
    end[label]+=1
 if verbose:print('  end',end.most_common(5))
 if not ear and not endlist:return 'x'
 if not ear:return 'noStart'
 if not endlist:return 'noGoal'
 if not set(ear)&set(endlist):return 'flip'
 return 'path'

def find(seed,p,g):
 side=int(np.sign(p[0]));o,tr=load(seed,('left','right'));t=treetop(o);gifts=look(scan(seed,side,o),t,side)
 if not gifts:return
 item=min(gifts,key=lambda a:norm(p-a[0]))
 print(seed,mm(t),mm(item[0]),mm(item[1]),round(item[2],1),'r',mm(size(item)),round(item[3]*4.e-6/item[1].prod(),2))
 opts=sorted(proposals([item],t,side,[],[]),key=lambda a:a[0]);by=Counter();good=[];reasons={}
 for c,x,b,r,a,k,u in opts:
    if next(seek(g,a,side,t),None):by['ok']+=1;good.append((k,u));continue
    why=check(g,a,side,t);by[why]+=1
    if not why in reasons and k in(-52,-44,-36,4,36,68,76,84,92):reasons[why]=a,k,u
 print(by,good[:9]);
 for k in ('noStart','noGoal','path','flip','x'):
    if k not in reasons:continue
    gen,phi,turn=reasons[k];print(k,phi,turn);check(g,gen,side,t,True)

if __name__=='__main__':
 import re,ast
 g=Routes()
 for line in (T/'runs'/'left4.log').read_text().splitlines():
    c=line.split()[0];i=int(line.split()[1]) if c!='total' else 0
    if c!='reach' and not str(i) in sys.argv[1:]:continue
    p=np.array(ast.literal_eval(re.findall(r'\[[^\]]+\]',line)[0]))*.001;find(i,p,g)
 g.close()
