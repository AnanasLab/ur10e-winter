import os,numpy as np
from pathlib import Path
D=Path(os.environ['S'])/'runs'
def grid(k):return {int(a[0]):a for a in map(str.split,(D/f'insert_{k}.log').read_text().splitlines()) if a[0].isdigit() and len(a)==11}
a,b=map(grid,'ef');print(len(a),len(b),'lost',a.keys()-b.keys(),'new',b.keys()-a.keys())
for m in [a,b]:
 data=np.array([[abs((int(x[6])+int(x[-2])+180)%360-180),float(x[-1]),float(x[7]),float(x[8])] for x in m.values()]);print('aligned',sum(data[:,0]<=20), 'mean',np.mean(data,axis=0).round(3),'max',data.max(axis=0))
for i in list(a.keys()&b.keys())[:16]:print(*b[i],a[i][-3:])
