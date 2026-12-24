from watch import *
from track import *
from agent import look
from ast import literal_eval
import re
def steps(batchs):
 for batch in batchs:
    for folder in sorted((T/'tests'/batch).glob('[0-9]*')):
        i=folder.name
        lines=(T/'runs'/(batch+'.log')).read_text().split('SEED '+i+' ')[-1].split('SEED')[0].splitlines();j=0
        for line in lines:
            if line.startswith(('SCAN','PLAN')):j+=1
            if not line.startswith('PLAN'):continue
            if not (folder/f'{j}.pkl').exists():continue
            a,b,c= [obs(batch,i,k) for k in (0,j-1,j)]
            v,u=[np.array([t[:2,3]for k,d,t in a['eval']])for a in (b,c)]
            p,goal,*_= [np.array(literal_eval(y))*.001 for y in re.findall(r'\[[^\]]+\]',line)]
            idx=norm(v[:-1]-p,axis=1).argmin()
            yield (batch,i,j),a['obs'],b['obs'],c['obs'],v,u,idx,c['eval'],p,goal
if __name__=='__main__':
 err=[];gap=[]
 for tag,o,x,y,v,u,idx,truth,p,goal in steps(sys.argv[1:]):
    c=treetop(y)
    if c is None:continue
    side=1 if p[0]>0 else -1
    box=min(look(x,treetop(x),side),key=lambda b:norm(p-b[0]));r=box[1].mean()/2
    a={side:side_map(o,side)};m=tracking(a,y,side)
    pred=locate(m,goal,r)
    print(tag,truth[idx][0],mm(r),mm(u[idx]),'goalErr',mm(norm(u[idx]-goal)), 'r',mm(norm(u[idx]-u[-1])),end=' ')
    if pred is None:print('hidden');continue
    z,s=pred;d=norm(z-u[idx]);err.append(d);print('obs',mm(z),round(s,2),'r',mm(norm(z-c)),'err',mm(d))
    for j,k in enumerate(v[:-1]):
        if j==idx or norm(k-v[-1])>.19:continue
        t=1 if k[0]>v[-1,0] else -1
        m=tracking({t:side_map(o,t)},y,t);b=locate(m,k+.6*(c-v[-1]),.054,.05)
        if b is not None:print(' prior',j,mm(k),mm(u[j]),'est',mm(b[0]),'err',mm(norm(u[j]-b[0])))
 print(len(err),np.mean(err),np.median(err))
