from check_last import S, load, np, vision, agent, sys
from scipy.optimize import linear_sum_assignment
from collections import Counter
b=agent.Builder(None);z=Counter()
for key in list(range(16))+['repeat/104/6','repeat/122/0']:
 cams,lab=load(key)
 ps=b.scan(cams); centers,extra=vision.find(cams)
 d=np.array([[np.linalg.norm(p.xy-c[:2]) for p in ps] for f,c,r in lab]); match={j:i for i,j in zip(*linear_sum_assignment(d.clip(max=30))) if d[i,j]<30}
 for j,p in enumerate(ps):
    n=np.min([np.linalg.norm(p.xy-c[:2]) for c in centers],initial=1000);is_extra=n>=34
    neigh=min([np.linalg.norm(p.xy-q.xy) for q in ps if p is not q],default=1000)
    code='false' if j not in match else 'wrong' if lab[match[j]][0]!=p.f else 'ok'
    if is_extra or code!='ok' or neigh<46:print('scene',key,code,'extra' if is_extra else 'primary',round(n),round(neigh),p,'d',round(d[:,j].min(),2))
    if type(key)==int:z[(code,is_extra)]+=1
print(z)
