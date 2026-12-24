from checktrack import steps
from agent import mm,look,treetop
from vision import View,GRID,XY
from numpy.linalg import norm
import numpy as np
import sys

def texture(a,b,p,r):
    z=np.rint((p-XY[0,0])/GRID).astype(int)
    n=round(.8*r/GRID)
    sl=tuple(slice(max(0,i-n),i+n)for i in z[::-1])
    m=np.max(abs(a[sl].astype(float)-b[sl]),2)
    return round(np.mean(m>22)*100),round(np.median(m))

def check(batches):
    out=[]
    for tag,start,o,y,v,u,idx,truth,source,goal in steps(batches):
        side=1 if source[0]>0 else -1;cx=treetop(o);cy=treetop(y)
        if cx is None or cy is None:continue
        a=View(o,'wrist').top();b=View(y,'wrist').top()
        x=look(o,cx,side);z=look(y,cy,side)
        for p,sz,*_ in x:
            if norm(source-p)<.055:continue
            j=norm(v[:-1]-p,axis=1).argmin();diff=norm(v[j]-u[j]);err=norm(p-v[j]);obs=min([norm(p-q)for q,*_ in z]+[1.]);f,h=texture(a,b,p,sz.mean()*.5)
            if err>.024 or diff>.010 or obs>.020 or f>30:
                print('old',tag,truth[j][0],mm(p),mm(sz),mm([err,diff,obs]),f,h)
            out.append((err,diff,obs,f,h))
        for p,sz,*_ in z:
            j=norm(u[:-1]-p,axis=1).argmin();diff=norm(v[j]-u[j]);err=norm(p-u[j]);obs=min([norm(p-q)for q,*_ in x]+[1.]);f,h=texture(a,b,p,sz.mean()*.5)
            if err>.024 or diff>.010 or obs>.020 or f>30:
                print('new',tag,truth[j][0],mm(p),mm(sz),mm([err,diff,obs]),f,h)
    a=np.array(out); static=a[:,1]<.005
    print('unchanged',static.sum(),'moved',(~static).sum())
    for sel in (static,~static):
        if sum(sel):print(np.percentile(a[sel,3:],[0,20,50,80,95,100],axis=0))
if __name__=='__main__':check(sys.argv[1:])
