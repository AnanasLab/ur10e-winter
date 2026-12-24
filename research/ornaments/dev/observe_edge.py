from data import *
from refcup import *
for i in [17,20,24,22]:
 if not (A/f'data/view-{i}-east.pkl').exists():continue
 o,R,_=read(i);v=cameras(o);top=crown(v)
 pts=np.array(list(sites(top))); idx=lambda p:np.argmin(np.linalg.norm(pts-p,axis=1));ref={idx(T[:3,3]):T[:3,3] for k,T in R.items() if k.startswith('noel')}
 obs,Fr,_=read('view-%d-east'%i);vs=cameras(obs)[:2]+v
 loc={j:(p,s) for j,p,s in locate(vs,top)}
 print(i,'far',[(j,'miss' if j not in loc else (float(round(loc[j][1].sum(),2)),((loc[j][0]-ref[j])*1000).round(1).tolist() if j in ref else 'ghost')) for j in [2,11,15] if j in ref or j in loc])
