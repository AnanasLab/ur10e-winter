from pairs import *
from agent import mm, norm
import glob

def samples(files):
 for batch in files:
    for folder in sorted((T/'tests'/batch).glob('[0-9]*')):
        i=folder.name
        for j in range(1,len(list(folder.glob('*.pkl')))):
            if not (folder/f'{j-1}.pkl').exists():continue
            start,x,y=[obs(batch,i,k) for k in (0,j-1,j)]
            v,u=[np.array([t[:2,3]for k,d,t in a['eval']])for a in (x,y)]
            step=norm(u-v,axis=1);idx=step[:-1].argmax()
            if step[idx]<.025:continue
            yield (batch,i,j),start['obs'],x['obs'],y['obs'],v,u,idx,y['eval']

def sample(view,grid):
    p=view.px(np.dstack((grid,np.zeros(grid.shape[:2])))).reshape(grid.shape).astype('f')
    return cv.remap(view.im,p,None,cv.INTER_LINEAR)

def images(old,new,side,c,pts=None):
    key='left' if side>0 else 'right'
    y,x=np.mgrid[-.20:.21:.001,0:.34:.001];grid=np.dstack((c[0]+x*side,c[1]+y))
    a,b=[sample(View(o,key),grid) for o in (old,new)]
    d=cv.absdiff(a,b).astype(float);diff=d.max(2)
    rgb=b.astype('f');r,g,l=rgb.transpose(2,0,1)
    fg=((diff>14)&(rgb.max(2)>30)&~((g>1.09*r)&(g>1.04*l)))
    out=np.stack([fg.astype('uint8')*255]*3,-1)
    src=np.hstack([a,b,np.clip(d*2,0,255).astype('uint8'),out]);
    if pts is not None:
        for p in pts:
            if not .014<(p[0]-c[0])*side<.31:continue
            for k in (1,3):
                uv=np.rint((p-c)*[1000*side,1000]+[k*x.shape[1],200]).astype('i');cv.drawMarker(src,uv,(255,20,255),cv.MARKER_CROSS,18);cv.circle(src,uv,51,(255,180,30),1)
    return src
if __name__=='__main__':
 out=[]
 for tag,o,x,y,v,u,idx,truth in samples(sys.argv[1:]):
    print(tag,mm(u[idx]),mm(u[-1]),truth[idx][0]);k=int(np.sign(v[idx][0]-v[-1,0]));out.append(images(o,y,k,treetop(y),u[:-1]));
    if len(out)==2:
        cv.imwrite(f'lab/watch_{tag[0]}_{tag[1]}_{tag[2]}.jpg',np.vstack(out)[:,:,::-1],[1,94]);out=[]
