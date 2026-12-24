from data import *
from agent import mm

def obs(batch,i,j):
 return pickle.load(open(T/'tests'/batch/str(i)/(str(j)+'.pkl'),'rb'))

def frames(o):
 return [(k,View(o,k)) for k in o['images']]

def pairs(batch,i,a,b):
 x,y=[obs(batch,i,j) for j in (a,b)];old,new=x['obs'],y['obs'];t=treetop(old);print(i,a,b,mm(t),mm(treetop(new)))
 for s in (x,y):print([mm(v[:2,3]) for k,d,v in s['eval']])
 out=[]
 for k,v in frames(old):
    w=View(new,k);u=v.px(np.c_[t+[[.25,0],[-.25,0],[0,.25],[0,-.25],[0,0]],np.zeros(5)]);print(k,mm(v.cam[:3,3]),np.round(u).astype(int).tolist());
    cu,cvv=u[-1].astype(int);r=272;h=202;y0,y1=max(0,cvv-h),min(v.im.shape[0],cvv+h);x0,x1=max(0,cu-r),min(v.im.shape[1],cu+r);im=v.im[y0:y1,x0:x1];im2=w.im[y0:y1,x0:x1]
    if im.size==0:continue
    diff=cv.absdiff(im,im2);diff=np.uint8(np.clip(diff.astype(float)*2,0,255));o=np.zeros((h*2,r*6,3),'uint8');o[:im.shape[0],:3*im.shape[1]]=np.hstack([im,im2,diff]);out.append(o)
 cv.imwrite(f'lab/pair{i}_{a}_{b}.jpg',np.vstack(out)[:,:,::-1],[1,95])

if __name__=='__main__':
 for arg in sys.argv[2:]:pairs(sys.argv[1],*map(int,arg.split(',')))
