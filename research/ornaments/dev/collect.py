from data import *
from vision import *
from spheres import *
from magnets import *
from hang import *
from glob import glob
from time import monotonic

def test(name):
 src=name[5:-4];o,R,_=read(src);v=cameras(o);ev=[evidence(c) for c in v]; pts=np.array([T[:3,3] for k,T in R.items() if k.startswith('ball') and T[0,3]>0]);names=[k for k,T in R.items() if k.startswith('ball') and T[0,3]>0];t=monotonic();found=spheres(ev,.24);dt=monotonic()-t;P=np.array([p for p,_ in found]);sc=np.array([s for p,s in found]); D=np.linalg.norm(P[:,None,:2]-pts[:,:2],axis=2);dr=abs(P[:,None,2]-pts[:,2]);
 return [(r,(D[i,:].min()),dr[i,D[i,:].argmin()]) for i,r in enumerate(sc)],[(sc[D[:,i].argmin()],D[:,i].min(),dr[D[:,i].argmin(),i]) for i in range(len(pts))],dt
if __name__=='__main__':
 P=[];G=[];ts=[]
 for name in sorted(glob('data/berries-*-*-*check.pkl')+glob('data/??.pkl')):
    p,g,t=test(name);P.extend(p);G.extend(g);ts.append(t)
 P=np.array(P);G=np.array(G);print('n',len(P),len(G),'t',np.round(np.percentile(ts,[10,50,90,100]),3))
 for r in [.25,.30,.34,.36,.38,.4,.42,.45,.46,.5,.55]:
    p=P[P[:,0]>r];g=G[G[:,0]>r];print(r,len(p),'fp',sum(p[:,1]>.024),'found',sum(g[:,1]<.016),'accurate',sum((g[:,1]<.004)&(g[:,2]<.001)))
