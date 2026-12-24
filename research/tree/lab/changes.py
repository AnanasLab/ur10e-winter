from pairs import *
from vision import side_map,tracking,look
from numpy.linalg import norm

def overlays(batch,i,j):
    a,b,c=[obs(batch,i,k)for k in(0,j-1,j)]
    p,q,r=[it['obs']for it in(a,b,c)];v,u=[np.array([t[:2,3]for k,d,t in it['eval']]) for it in(b,c)]
    idx=norm(u[:-1]-v[:-1],axis=1).argmax();side=1 if v[idx,0]>v[-1,0]else -1
    cam='left' if side>0 else 'right';tree=u[-1];items=[(k,d,t)for k,d,t in c['eval'] if norm(t[:2,3]-tree)<.338]
    base=side_map(p,side);after=side_map(r,side);ms=tracking({side:base},r,side);delta=tracking({side:side_map(q,side)},r,side)
    front=View(r,'wrist').top();a=View(q,'wrist').top();diff=cv.absdiff(front,a).max(2);wrist=mask(front,tree,side)
    def cut(im,name):
        y,x=np.rint((tree-XY[0,0])/GRID).astype(int)[::-1]
        if im.ndim==2:im=cv.cvtColor(im.astype('uint8'),cv.COLOR_GRAY2RGB)
        z=im[max(y-100,0):y+141,x-179:x+21] if side==-1 else im[max(y-100,0):y+141,x-20:x+180][:,::-1]
        z=cv.resize(z,(366,440),interpolation=cv.INTER_LINEAR)
        cv.putText(z,name,(4,26),cv.FONT_HERSHEY_SIMPLEX,.65,(245,255,90),1,cv.LINE_AA);return z
    before=side_map(q,side)
    out=[cut(gt(after,items),'%s %s.%s side'%(batch,i,j)),cut(gt((np.dstack((delta*204,ms*201,ms*90))).astype('uint8'),items),'step red / all green'),cut(gt(front,items),'wrist'),cut(gt(np.dstack((np.minimum(255,2*diff.astype(int)),wrist*200,wrist*150)).astype('uint8'),items),'wrist changes')]
    return np.hstack(out)

if __name__=='__main__':
 out=[]
 for k in sys.argv[1:]:out.append(overlays(*[int(v) if v.isdigit() else v for v in k.split('.')]))
 cv.imwrite('lab/deltas.jpg',np.vstack(out)[:,:,::-1],[1,96])
