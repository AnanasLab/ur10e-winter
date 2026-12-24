from gaps import *
def get(seed,side):
    o,t=load(seed,('left','right')); v=View(scan(seed,side,o),'wrist');tree=treetop(o);im=v.top();m=mask(im,tree,side);m[X*side<.005]=0
    return im,m,t,tree
def panel(seq):
 out=[]
 for n,s in seq:
    im,m,t,z=get(n,s);flip=s==-1;im=im[:,::s][:,-340:];m=m[:,::s][:,-340:];m=np.dstack((m,m,m))*200
    out.append(np.hstack((im,m)))
 return np.vstack(out)
for i,r in enumerate([[(41,1),(121,1),(122,1)],[(40,-1),(116,-1),(107,-1)],[(123,-1),(42,-1),(132,1)]]):cv.imwrite('lab/sample%d.jpg'%i,panel(r)[:,:,::-1])
