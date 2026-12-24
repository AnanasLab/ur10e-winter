from data import *
from agent import *
from time import perf_counter
from scipy.optimize import linear_sum_assignment
from collections import Counter
from check import seeds

def mistakes(seed,look=look,show=False,paint=False):
    o,t=load(seed,('left','right'));truth=np.array([v[:2,3]for k,s,v in t]);tree=treetop(o);actual=truth[:-1]
    result=[]
    ims=[]
    for side in (-1,1):
        obs=scan(seed,side,o)
        det=look(obs,tree,side);result+=det
        if paint:
            im=View(obs,'wrist').top();m=mask(im,tree,side)
            ims.append(np.hstack((im[:,:(X.shape[1]//2)] if side==-1 else im[:,X.shape[1]//2:],)))
    pred=np.array([p for p,*_ in result]).reshape(-1,2)
    cost=norm(actual[:,None,:]-pred[None,:,:],axis=2)
    row,col=linear_sum_assignment(np.minimum(.040,cost));err=np.full(7,np.inf);err[row]=cost[row,col]
    extra=set(range(len(pred)))-set(col[err[row]<.030]);torec=Counter()
    if max(err)>.019 or extra:
        msg=[]
        for k,r in enumerate(err):
            if r>.019:
                msg.append('%s%s(%s)'%(t[k][0],mm(actual[k]),mm(r) if r<1 else 'miss'))
                torec[t[k][0]]+=1
        for k in extra:msg.append('FP%s@%s'%(mm(result[k][0]),mm(result[k][1])))
        if show:print(seed,','.join(msg))
    if paint:
        im=np.hstack(ims);m=np.where(X>0,mask(im,tree,1),mask(im,tree,-1)).astype('uint8')
        overlay=gt(im,t,False);maskm=np.dstack([m*128]*3)
        for p,d,angle,area in result:
            poly=cv.boxPoints((tuple((p-XY[0,0])/GRID),tuple(d/GRID),angle)).astype('i');cv.polylines(maskm,[poly],True,(255,255,255),1);cv.drawMarker(overlay,np.rint((p-XY[0,0])/GRID).astype(int),(5,255,20),cv.MARKER_CROSS,12,1)
        return np.vstack((overlay,maskm))
    return err,len(extra),torec

def measure(detect=look,nums=seeds):
    t0=perf_counter();stats=[];n=0;bad=Counter()
    for num in nums:
        err,fp,k=mistakes(num,detect,True);stats.extend(err);n+=fp;bad+=k
    e=np.array(stats)*1e3;print('secs',round(perf_counter()-t0,1),'gifts',len(stats),'ok',[(th,(e<th).sum().item()) for th in [5,10,15,20,30,40]],'fp',n,bad)
if __name__=='__main__':
 if len(sys.argv)>1:
    cv.imwrite('lab/sample.jpg',np.vstack([mistakes(int(i),look,paint=True)for i in sys.argv[1:]])[:,:,::-1])
 else:measure()
