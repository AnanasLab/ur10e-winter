import os,numpy as np
from pathlib import Path
s=Path(os.environ["S"])/"runs"
d,e=[list(map(str.split,(s/("insert_"+a+".log")).read_text().splitlines())) for a in "de"]
for m in (d,e):
 print(len(m),sum(len(l)==11 for l in m),"med calc",np.round(np.median([float(l[7]) for l in m]),3),"w/twist",sum(len(l)==11 and int(l[9])!=0 for l in m),"w/tilt",sum(len(l)==11 and int(l[8])!=0 for l in m))
for a,b in zip(d,e):
 if len(b)>len(a):print("new",*b)
 if len(b)<len(a):print("lost",*a)
