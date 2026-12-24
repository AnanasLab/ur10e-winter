from data import *
from pairs import obs
from vision import look
from motion import norm
from agent import mm
from check import seeds

def cases(series):
 if not series:
    for i in seeds:
        o,truth=load(i,('left','right'))
        for s in (-1,1):yield str(i),scan(i,s,o),truth,s
 for tag in series:
    for folder in sorted((T/'tests'/tag).glob('[0-9]*')):
        for k in range(1,len(list(folder.glob('*.pkl')))):
            y=obs(tag,folder.name,k);o=y['obs'];s=int(np.sign(View(o,'wrist').cam[0,3]));yield f'{tag}/{folder.name}/{k}',o,y['eval'],s

def comps(tag,o,truth,s):
    tree=treetop(o)
    if tree is None:return
    im=View(o,'wrist').top();m=mask(im,tree,s);n,label,st,_=cv.connectedComponentsWithStats(m)
    for j in np.flatnonzero(st[1:,4]>525)+1:
        x,y,w,h,area=st[j];a=(label[y:y+h,x:x+w]==j).astype('uint8');grid=XY[y:y+h,x:x+w];pts=grid[a>0]
        p,d,r=cv.minAreaRect(pts);p=np.array(p)
        if p[0]*s<0 or norm(tree-p)<.18 or max(d)<.15 or max(d)>.29:continue
        members=[(k,z,t)for k,z,t in truth[:-1] if norm(pts-t[:2,3],axis=1).min()<.017]
        if not members:continue
        fill=len(pts)*GRID**2/np.prod(d);conv=cv.contourArea(cv.convexHull(pts))/np.prod(d);b=list(divide(a,grid));rec=len(b)
        u,v=cv.boxPoints((tuple(p),d,r))[:2];theta=np.deg2rad(r)+(np.pi/2 if d[1]>d[0]else 0);axis=np.array([np.cos(theta),np.sin(theta)])
        pr=(pts-p)@axis;bins=np.histogram(pr,10)[0];f=bins.min()/bins.max();g=bins[2:-2].min()/bins.max()
        desc='|'.join(f'{k[0]}{max(mm(z[:2]))}'for k,z,t in members)
        yield f'{tag} {mm(p)} {mm(sorted(d))} {fill:.2f} {conv:.2f} {f:.2f} {g:.2f} {desc} {len(members)} {rec}'
if __name__=='__main__':
 for args in cases(sys.argv[1:]):
    for l in comps(*args):print(l)
