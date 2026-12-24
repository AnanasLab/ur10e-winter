from testslant import *
import re,ast

def bundle(path,tree,verbose=False):
    arm=fk(path,0)
    t=INV@arm['tool0'];e=INV@arm['forearm_link']
    a=(e@np.array([.043,-.050,.450,1.]))[:,:3]-np.r_[tree,0.]
    b=(t@np.array([.045,-.078,-.003,1.]))[:,:3]-np.r_[tree,0.]
    A=a+e[:,:3,:3]@np.array([.028,-.037,.057]); B=b+t[:,:3,0]*.064
    def gap(v):
        h=v[:,2];r=np.interp(h,[.0,.084,.114,.137,.166,.212,.314,.455,.54,.63,.66],[.076,.076,.155,.237,.237,.216,.19,.143,.065,.022,0])
        return np.hypot(*v[:,:2].T)-r-.005
    line=np.array([gap(k*b+(1-k)*a) for k in np.arange(0,1.01,.2)])
    arc=np.array([gap(k*B+(1-k)*A-np.array([.0,.0,.08])*4*k*(1-k)) for k in np.arange(0,1.01,.2)])
    idx=arc.min(0).argmin()
    if verbose:print('a',mm(a[idx]),'b',mm(b[idx]),'A',mm(A[idx]),'B',mm(B[idx]),end=' ')
    return mm(np.array([line.min(),arc.min(),gap(a).min(),gap(A).min(),gap(B).min(),gap(b).min()]))

if __name__=='__main__':
 g=Route();tried=[];count=0
 for line in (T/'runs/sltest.log').read_text().splitlines():
    if line.startswith('seed'):t=np.array(ast.literal_eval(line.split(' ',2)[2]))*.001
    if not line.startswith('TEST') or 'contacts' not in line:continue
    seed,idx=map(int,line.split()[1:3]);s,p,goal,b=[np.array(ast.literal_eval(k))*.001 for k in re.findall(r'\[[^]]+\]',line)[:4]];d=(goal-b)/norm(goal-b);side=int(np.sign(p[0]));o,h=load(seed,('left','right'));gifts=look(scan(seed,side,o),treetop(o),side)
    v=min(gifts,key=lambda k:norm(k[0]-p));a=p-d*np.clip(v[1].mean()*.5+.039,.078,.109);opt=ast.literal_eval(re.findall(r'\([^)]*\)',line)[0]);x,r=input_path(a,b,side,opt[4],opt[:2],opt[2:4]);q,ok=ik(x,r);way=np.vstack((g.look[side],q));path=np.linspace(way[:-1],way[1:],13).reshape(-1,6)
    print(seed,idx,side,'LEAD' if 'lead_' in line else '----',opt[-1],bundle(path,t,True))
 g.close()
