from measure import *
import cv2
# Estimate residual evidence for an exterior ring. Check if a consistent
# outer, slightly larger circle in multiple images outranks internal detail.
def test():
 data=[]
 for name,o,ps in cases():
  ev=[evidence(c) for c in cameras(o)]; pred=spheres(ev,.315)
  if not pred:continue
  q=np.stack([p for p,s in pred]); m=np.linalg.norm(ps[:,:2,None]-q[None,:,:2].transpose(0,2,1),axis=1);j=m.argmin(0);dp=ps[j]-q
  det=np.stack([score(ev,q),score(ev,q+[0,0,.0025]),score(ev,q-[0,0,.0025])]);
  delta=np.array([-1,0,1,2,3])*.0025; h=grid(.003,.003,.0015);u=(q[:,None,None]+delta[None,:,None,None]*Z+h).reshape(-1,3)
  rings=[]
  for c,off,im,_ in ev:
   uv=contour(c,u,u[:,2],T[::2])-off;rad=uv-(c.project(u)-off)[:,None];step=rad/np.linalg.norm(rad,axis=2,keepdims=True)
   pk=lookup(im,uv); near=lookup(im,uv+3*step); outer=lookup(im,uv+6*step); inner=lookup(im,uv-3*step)
   z=cv2.GaussianBlur(im,(9,9),1.4);d=lookup(z,uv);
   a=np.stack([pk.mean(1),near.mean(1),outer.mean(1),inner.mean(1),d.mean(1),np.mean(pk>.16,1),np.mean((pk>.18)&(near<.12),1),np.mean((pk>.18)&(outer<.1),1)],1)
   rings.append(a.reshape(len(q),len(delta),len(h),-1))
  data.append((name,q,dp,m.min(0),np.stack(rings,3).astype('f'),det))
 with open('dev/rings.pkl','wb') as f:pickle.dump(data,f,protocol=5)
 print(len(data),'ok')
if __name__=='__main__':test()
