import re,json,numpy as np
st=[];a=[];miss=[]
for m in ['berries','fir','sprig']:
 for l in open('logs/'+m+'.log'):
    if l.startswith('scene '):arg=int(l.split()[1]);continue
    if l.startswith('cup '):j=int(l.split()[1]);delta=json.loads(l.split('err ')[1].split(' angle')[0]);continue
    if (' dock6 ' in l) and ' eye ' in l:
        d=np.array(json.loads(l.split(' eye ')[1].split(' contact')[0]));w=float(l.split()[2]);
        a=(m,arg,j,w,delta,d.tolist(),l.split('contact ')[1].strip());continue
    if l.startswith('check ') and a:
        (st if 'stayed' in l else miss).append(a);a=[]
print('stayed',len(st));print('err median 5 95 min max',np.percentile(np.array([r[-2] for r in st]),[50,5,95,0,100],axis=0).round(2).tolist());print('cup_z',np.percentile(np.array([r[-3] for r in st]),[50,5,95,0,100],axis=0).round(2).tolist())
print('miss',len(miss));print(*miss,sep='\n');print('beyond',*[r for r in st if r[-2][-1]>.8 or r[-2][-1]<-1.6],sep='\n')
