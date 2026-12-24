from data import *
from refcup import *
from glob import glob
for i in [17,20,24,22]:
 o,R,_=read(i);v=cameras(o);top=crown(v)
 pts=np.array(list(sites(top))); idx=lambda p:np.argmin(np.linalg.norm(pts-p,axis=1));ref={idx(T[:3,3]):T[:3,3] for k,T in R.items() if k.startswith('noel')}
 allviews=[]
 for name in ['east','north','outer','all']:
    if name!='all':
        if not (A/f'data/view-{i}-{name}.pkl').exists():break
        obs,Fr,_=read('view-%d-%s'%(i,name));vs=cameras(obs)[:2];allviews.extend(vs)
    else:vs=allviews
    loc={j:(p,s) for j,p,s in locate(vs,top)}
    print(i,name,'near',[(j, round(v[1].sum(),2)) for j,v in loc.items() if j in [2,3,4,8,13]],'far',[(j,'miss' if j not in loc else (round(loc[j][1].sum(),2),((loc[j][0]-ref[j])*1000).round(1).tolist() if j in ref else 'ghost')) for j in [9,10,14] if j in ref or j in loc])
