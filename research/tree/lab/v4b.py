from gaps import *
from vision import XY
from time import perf_counter

def mask4(im,tree,side=0):
    a=im.astype('f')
    bg=np.median(a[::4,::4][X[::4,::4]*side >= 0],axis=0)
    grey=a.mean(2)
    # Differences in chromaticity and local variation separate dark wrapping from table/shadow.
    fg=np.abs(a-grey[...,None]*bg/bg.mean()).max(2)>8.0
    textured=cv.blur(abs(grey-cv.blur(grey,(7,7))),(5,5))>5.7
    bright=grey>1.26*bg.mean()
    keep=(a.max(2)>.60*bg.max()) & ((a.min(2) < 207)|(np.ptp(a,axis=2)>19))
    keep &= (np.ptp(a,axis=2)>14) | (grey<165)
    keep &= (X*side>-.1)&(abs(X)<.646)&(abs(Y)<.262)&(np.hypot(X-tree[0],Y-tree[1])>.145)
    m=((fg|bright)&keep).astype('uint8')
    m=cv.morphologyEx(m,cv.MORPH_OPEN,np.ones((3,3),'uint8'))
    m=cv.morphologyEx(m,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    cv.drawContours(m,cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
    return m


def divide(a,xy):
    pts=xy[a>0]
    p,d,r=cv.minAreaRect(pts)
    if max(d)<.154 or max(d)<.20 and min(d)<.106 and len(pts)*GRID**2>.735*np.prod(d):
        yield pts
        return
    dist=cv.distanceTransform(np.pad(a,1),cv.DIST_L2,5)[1:-1,1:-1]
    # Peaks separated by at least the width of a small box. Grow regions from cores.
    seeds=[]
    core=dist.copy()
    while True:
        idx=np.unravel_index(core.argmax(),core.shape)
        if core[idx]<10:break
        p=xy[idx];seeds.append(p)
        core[((xy-p)**2).sum(2)<.089**2]=0
    if len(seeds)<2:
        if dist.max()>10:yield pts
        return
    delta=((pts[:,None]-np.array(seeds))**2).sum(2)
    for i,p in enumerate(seeds):
        z=pts[(delta.argmin(1)==i)&(delta[:,i]<.088**2)]
        if len(z)>490:yield z


def boxes4(m):
    n,label,st,_=cv.connectedComponentsWithStats(m)
    for j in np.flatnonzero(st[1:,4]>525)+1:
        x,y,w,h,area=st[j]
        a=(label[y:y+h,x:x+w]==j).astype('uint8')
        for pts in divide(a,XY[y:y+h,x:x+w]):
            c,d,r=cv.minAreaRect(pts)
            if min(d)<.039 or max(d)<.062 or max(d)>.205:continue
            p=np.mean(pts,axis=0)*.55+.45*np.array(c)
            yield p,np.array(d),r,len(pts)


def find4(im,tree,side):
    m=mask4(im,tree,side)
    return [g for g in boxes4(m) if g[0][0]*side>=0 and np.linalg.norm(g[0]-tree)>.2]

def look4(obs,tree,side):return find4(View(obs,'wrist').top(),tree,side)
if __name__=='__main__':measure(look4)
