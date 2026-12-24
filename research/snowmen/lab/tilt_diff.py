import pathlib,os
s=pathlib.Path(os.environ['S'])/'runs'
a,b=[(s/('test_'+v+'_tilts.log')).read_text().splitlines()[1:] for v in ['work','wide']]
for rows in [a,b]:
 n=[int(t.split()[4]) for t in rows if t.split()[0].isdigit()];print('cases',len(n),'accessible',sum(t>=0 for t in n),'near up',sum(0<=t<10 for t in n),'no grasp',n.count(-1))
for x,y in zip(a,b):
 orig=x.split();new=y.split(); assert orig[:4]==new[:4]
 if orig[4]!=new[4]:print(*orig[:5],'=>',new[4])
