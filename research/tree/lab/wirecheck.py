"""Check the conservative bundle approximation on chosen paths."""
from data import *
from agent import *
from motion import *
from checktrack import steps
import ast,re,collections

def estimate(q,tree):
    z=np.r_[tree,0.];arm=fk(np.linspace(q[:-1],q[1:],22).reshape(-1,6),0)
    fa,pl=INV@arm['forearm_link'],INV@arm['tool0']
    a=(fa@[.071,-.087,.507,1.])[:,:3]-z
    b=(pl@[.109,-.078,-.003,1.])[:,:3]-z
    c=(fa@[.043,-.050,.450,1.])[:,:3]-z
    start=(pl@[.045,-.078,-.003,1.])[:,:3]-z
    def clearance(p):
        return np.hypot(*p[...,:2].T)-np.interp(p[...,2],[.0,.084,.114,.137,.166,.212,.314,.455,.54,.63,.66],[.076,.076,.155,.237,.237,.216,.19,.143,.065,.022,0])-.005
    def gap(f,l,sag):return min(clearance(f+(l-f)*s-4*s*(1-s)*sag*Z).min()for s in np.linspace(0,1,7))
    def gap2(t):
        s=t
        v=(1-t)*a+t*b;L=np.sqrt(np.maximum(.345**2-np.sum((a-b)**2,axis=1),0))
        return np.min(clearance(v)-np.sqrt(s*(1-s))*L)
    return mm(np.array([gap(a,b,d)for d in (0,.07,.124)]+[gap(c,start,.08),min(gap2(t)for t in np.linspace(0,1,7))]))

def check(batches):
    ro=Routes();results=[]
    for (batch,seed,j),o,prev,post,v,u,idx,truth,source,goal in steps(batches):
        data=(T/'runs'/(batch+'.log')).read_text().split('SEED '+seed+' ',1)[1].split('SEED')[0]
        steps0=[l for l in data.splitlines() if l.startswith(('PLAN ','SCAN '))];line=steps0[j-1];lead='lead_' in data.split(line)[1].split('OBS ')[0]
        t=treetop(prev);side=int(np.sign(source[0]));items=look(prev,t,side);deg=int(line.split('deg ')[-1].split()[0]);turn=int(line.split('turn ')[-1].split()[0]);opts=list(proposals(items,t,side,[],[]))
        it=min([it for it in opts if it[-2:]==(deg,turn)],key=lambda it:norm(it[2]-source),default=None)
        if it is None or norm(it[2]-source)>.03:continue
        way=next(seek(ro,it[5],side,t),None)
        if way is None:continue
        opt,path=way;path=wrap(ro,path,side,t);actual=ast.literal_eval(re.findall(r'\([^)]*\)',line)[0]);x=estimate(path,t);results.append(x)
        if lead or x[1]<26:print('hit' if lead else '   ',batch,seed,j,deg,turn,x,actual,'match',actual==opt)
    ro.close();z=np.array(results);print('n',len(z),'pct',np.round(np.percentile(z,[0,3,5,10,20,50],axis=0),1))
if __name__=='__main__':check(sys.argv[1:])
