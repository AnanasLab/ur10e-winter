import re, json, numpy as np
for mode in ['staging','cones','berries','fir','sprig']:
 cases=[];cerr=[]; init=None
 for l in open('logs/'+mode+'.log'):
    if l.startswith('scene '):arg=l.split()[1]
    if l.startswith('pick '):
        part=l.split(' err ')
        if len(part)<2 or ' site ' not in l:continue
        diff=json.loads(part[1].split(' rot')[0]); diameter=round(json.loads(part[1].split(' site ')[1])[2]*2);init=(diameter,diameter-2*diff[2],arg,part[0]);continue
    if re.search(r'^\d+\.\d+ (take|lift)5 ',l) and init:
        d,r,arg,name=init;w=float(l.split()[2]);cases.append([r,w]);
        if abs(r-w-1.1)>.75 or abs(d-r)>1:cerr.append((name,arg,d,r,w))
        init=None
    if re.search(r'^\d+\.\d+ (take|lift)4 ',l) and init:last=l.split()[:3]
    if re.search(r'^\d+\.\d+ observe ',l) and init:cerr.append((init[3],init[2],init[0],init[1],'aborted'));init=None
 if not cases:continue
 print(mode,len(cases),'compression',np.percentile(np.array(cases)@[1,-1],[0,50,100]),'err',cerr)
