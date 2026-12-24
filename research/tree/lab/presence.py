from data import *
from checktrack import steps
from agent import mm,look,treetop,side_map
from numpy.linalg import norm

def changed(a,b,p,r):
    z=np.rint((p-XY[0,0])/GRID).astype(int);n=round(r/GRID)
    sl=tuple(slice(max(0,i-n),i+n)for i in z[::-1])
    return round(100*np.mean(np.max(cv.absdiff(a[sl],b[sl]),2)>22))
rows=[]
for tag,start,x,y,v,u,idx,truth,p,goal in steps(sys.argv[1:]):
    d=norm(u[idx]-u[-1]);shift=norm(u[-1]-v[-1]);side=1 if p[0]>0 else -1;cx=treetop(x);cy=treetop(y)
    if cx is None or cy is None:continue
    items=look(x,cx,side);before=[z for z,*_ in items if norm(z-p)>.062]; found=look(y,cy,side)
    path=goal-p;dr=path/norm(path)
    new=[z for z,*_ in found if all(norm(z-r)>.058 for r in before) and norm(z-cy)>.210 and norm(z-p-dr*np.clip((z-p)@dr,0,norm(path)))<.125]
    if d>.19 or new:
        a=View(x,'wrist').top();b=View(y,'wrist').top()
        print('%s/%s/%d %6s %4d true%s new%s change%s'%(*tag,truth[idx][0],mm(d),mm(u[idx]),mm(new),[changed(a,b,z,.045)for z in new]),flush=True)
    for s in (-1,1):
        a,b=[side_map(o,s) for o in (x,y)]
        for i,k in enumerate(v[:-1]):
            if i==idx or norm(k-v[-1])>.19 or s*(k[0]-v[-1,0])<0:continue
            mv=norm(k-u[i]);sz=truth[i][1];r=min(.065,.25*(sz[0]+sz[1]));z=k-[s*.018,-.003]
            row=[mm(mv),mm(shift),changed(a,b,k,r*.7),changed(a,b,k,r),changed(a,b,z,r*.7)]
            if row[0]>14:print(tag,i,row)
            rows.append(row)
arr=np.array(rows)
for filt in (arr[:,0]<6,(arr[:,0]>=6)&(arr[:,0]<15),arr[:,0]>=15):
    q=arr[filt];print(len(q),np.percentile(q,[0,20,50,80,95,100],axis=0).round(1))
