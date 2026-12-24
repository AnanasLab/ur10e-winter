from vis import *
from scipy.optimize import linear_sum_assignment
errs=[]
for i in range(16):
 cams,lab=load(i);t=time.monotonic();cs=find(cams);tt=time.monotonic()-t
 ds=np.linalg.norm(np.array([c[:2] for f,c,r in lab])[:,None]-np.array(cs)[None,:,:2],axis=2)
 ix,jx=linear_sum_assignment(ds)
 print(i,len(lab),len(cs),np.round(ds[ix,jx].max(),2),round(tt,2))
 for j,(f,c,r) in enumerate(lab):
    if ds[j].min()>20:print('miss',f,c.round(0))
    else:
        z=cs[ds[j].argmin()];errs.append((f,np.linalg.norm(z[:2]-c[:2]),z[2]));
        if i in (0,1):print('%9s'%f,(z[:2]-c[:2]).round(2),np.round(z[2],2))
 for j,c in enumerate(cs):
    if ds[:,j].min()>20:print('false',c.round(0))
for f in KEYS:print(f,np.percentile([e[1:] for e in errs if e[0]==f],[0,10,50,90,100],axis=0).T.round(2))
