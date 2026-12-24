from scancups import *
errs=[];off=[];agree=[];moved=[]
for f in sorted(Path('data').glob('*-starcheck.pkl')):
 o,r,_=read(f.stem); v=cameras(o);top=crown(v)
 if top is None:continue
 U=np.array(list(sites(top))); ix=lambda p: int(np.linalg.norm(U-p,axis=1).argmin())
 arr=sockets(v,top);actual={ix(m[:3,3]):m for k,m in r.items() if k.startswith('noel')};names=[0,1,2,7,8,12,13]; pk=[j for j in names if j in actual];hz=[j for j in pk if actual[j][2,2]>.93];
 loc={ix(m):s for m,s in arr}
 for m,s in arr:
  j=ix(m)
  if j not in actual:print('absent',j);continue
  val=np.linalg.norm(m-actual[j][:3,3])*1000
  if j in hz:errs.append(val)
  if val>5:off.append((f.stem,j,round(val,1),round(s,2)))
 for j in set(pk)-set(hz):moved.append((f.stem,j,round(np.arccos(actual[j][2,2])*57),j in loc))
 if int(f.stem.split('-')[1]) in range(17,29):
  first=sockets(cameras(read(f.stem.split('-')[1])[0]),top)
  for p,t in first:
   m,s=min(arr,key=lambda item:np.linalg.norm(item[0]-p));
   if np.linalg.norm(m-p)>.03:continue
   j=ix(p); a=actual[j][:3,3];agree.append(1000*np.array([np.linalg.norm(m-p),np.linalg.norm(m-a),np.linalg.norm(p-a)]))
print('postcheck',len(errs),np.percentile(errs,[50,90,100]).round(2));print('large',off);print('after move',moved);print('before N',len(agree),np.percentile(agree,[50,90,100],0).round(2))
