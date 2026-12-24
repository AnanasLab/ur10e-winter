from vis import *
from plan import *
from sorbonne.model import fk as links
from arm import TABLE
from agent import Builder
cc=np.array([-229.6,-97.6]);s=[np.array(x) for x in [[323.,-91.],[-140.,170.],cc]]
cams,_=load('c/22/17');b=Builder(None);b.towers=s;parts=b.scan(cams);print(parts);p=next(x for x in parts if x.f=='pompom' and x.xy[0]<0);m=b.plan(p,parts,s);print(m);q=m.q[3:9];print('tcp poses',poses(q)[0].round(1)); i=np.linspace(0,1,80);path=(q[:-1,None]+np.diff(q,axis=0)[:,None]*i[None,:,None]).reshape(-1,6)
F=links(path,target(q[0],.044)[-1]);ps={k:(np.linalg.inv(TABLE)@f)[:,:3,3]*1000 for k,f in F.items()}
for k,v in ps.items():
 d=np.hypot(np.linalg.norm(v[:,:2]-cc,axis=1),np.maximum(v[:,2]-95,0));j=d.argmin();print(k,d[j].round(1),j, v[j].round(1))
for j in range(0,len(path),40):print(j,'tcp',ps['tcp'][j].round(1),'w123',*[ps['wrist_%s_link'%i][j].round(1) for i in [1,2,3]])
