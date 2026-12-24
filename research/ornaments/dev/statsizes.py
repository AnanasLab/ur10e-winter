import numpy as np,pickle
d=pickle.load(open('dev/rings.pkl','rb'))
q,dp,m,e=[np.concatenate([x[i] for x in d]) for i in [1,2,3,4]]
base=np.concatenate([x[-1][0].sum(1) for x in d]); target=np.round(dp[:,2]/.0025).astype('i')+1
valid=(base>=.415)&(m<.016);good=target==1
print(len(m),valid.sum(),(valid&~good).sum())

def test(c,method='total'):
 v=e@c
 if method=='total':s=v.sum(3).max(2)
 if method=='cut':s=np.clip(v,.035,None).sum(3).max(2)
 if method=='boost':s=np.maximum(v-.03,0).sum(3).max(2)
 if method=='drop':s=np.sort(v,axis=3)[:,:,:,1:].sum(3).max(2)
 if method=='align':s=v.max(2).sum(2)*.5+v.sum(3).max(2)*.5
 s[q[:,2,None]+np.array([-1,0,1,2,3])*.0025<.022]=s.min()-1;s[q[:,2,None]+np.array([-1,0,1,2,3])*.0025>.048]=s.min()-1
 pred=s.argmax(1);marg=s.max(1)-s[:,1]
 print(method,c,'n', (valid&(pred!=target)).sum(),'worse', (valid&good&(pred!=target)).sum(),'better',(valid&~good&(pred==target)).sum(),'margin',np.round(np.percentile(marg[valid&~good],[0,30,50,80,100]),3))
 if method=='align' and c[1]==0 and c[3]==0:
  print(np.round(np.c_[q[:,2],target,base,s,pred][valid&~good],2))
for c in [[1,-.68,0,0,0,0,0,0],[1,0,0,0,0,0,0,0],[1,-.3,0,0,0,0,0,0],[1,-.6,-.2,0,0,0,0,0],[1,-.6,-.2,-.25,0,0,0,0],[1,-.7,0,-.3,0,0,0,0],[0,0,0,0,0,0,1,0]]:
 for mode in ['total','cut','drop','align']: test(c,mode)
