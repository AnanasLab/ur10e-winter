import re, json, numpy as np
for mode in ['cones','berries','fir','sprig']:
 cases=[];cerr=[]; init=None
 for l in open('logs/'+mode+'.log'):
    if l.startswith('scene '):arg=l.split()[1]
    if l.startswith('cup '):cup=l.split()[1]
    if ' rel [' not in l:continue
    def read(v):return np.array(json.loads(v))
    p,a=l.split(' rel [')[1].split('] [');p=read('['+p+']');a=read('['+a.split(']')[0]+']')*.001
    phase=l.split()[1];w=float(l.split()[2]);eye=p+(w/2+8.45)*a
    if phase=='seen':init=eye;continue
    if phase.startswith('dock') and init is not None:
        i=int(phase[4:]);err=np.linalg.norm(eye-init)
        if i==3:cases.append(err)
        if i<=3 and err>2.5:cerr.append((arg,cup,i,round(w),round(err,1)));init=None
 if cases:print(mode,len(cases),'avg',round(np.mean(cases),2),'err',cerr)
