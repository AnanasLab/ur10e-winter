from data import *
import time
from scipy.optimize import linear_sum_assignment
seeds=list(range(40,56))+list(range(100,136))
def assess(seed,write=False):
    o,t=load(seed,('left','right'));truth=np.array([v[:2,3] for k,s,v in t]);ctr=treetop(o)
    e=1 if ctr is None else np.linalg.norm(ctr-truth[-1]);ctr=truth[-1] if ctr is None else ctr
    maps=[View(scan(seed,k,o),'wrist').top() for k in (-1,1)]
    im=np.where(X[:,:,None]>0,maps[1],maps[0]);m=mask(im,ctr);b=list(boxes(m));pred=np.array([v[0] for v in b]).reshape(-1,2)
    a=np.linalg.norm(truth[:-1,None]-pred[None],axis=-1)
    row,col=linear_sum_assignment(np.minimum(.042,a));err=np.full(7,np.inf);err[row]=a[row,col]
    problems=[f'{t[i][0]}:{(truth[i]*1000).astype(int).tolist()}({round(err[i]*1000) if err[i]<1 else "-"})' for i in np.where(err>.018)[0]]
    for i in set(range(len(b)))-set(col[err[row]<.04]):problems.append('FP:'+str((pred[i]*1000).astype(int).tolist()))
    if problems or e>.01:print(seed,'fir',round(1000*e),len(b),' '.join(problems))
    if write:
        overlay=gt(im,t,True);mm=np.repeat((m*128)[:,:,None],3,2)
        for p,d,r,z in b:
            poly=cv.boxPoints((tuple((p-XY[0,0])/GRID),tuple(d/GRID),r)).astype('i');cv.polylines(mm,[poly],True,(255,255,255),1);cv.drawMarker(overlay,np.rint((p-XY[0,0])/GRID).astype(int),(5,255,20),cv.MARKER_CROSS,12,1)
        cv.imwrite(f'lab/check{seed}.jpg',np.vstack((overlay,mm))[:,:,::-1])
    return [e,len(b),*err]
if __name__=='__main__':
 t=time.time();a=np.array([assess(i,True) for i in ([int(s) for s in sys.argv[1:]] or seeds)]);e=a[:,2:].flatten()*1000;print('secs',round(time.time()-t,1),'tree mm',np.percentile(a[:,0]*1e3,[50,90,100]),'gifts',len(e),'pred',a[:,1].sum(),'err mm',np.percentile(e[e<40],[50,90,99]),[(th,(e<th).sum().item()) for th in [5,10,15,20,30,40]])
