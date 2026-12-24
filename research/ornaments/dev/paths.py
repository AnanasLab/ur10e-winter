from motion import *
from hang import *
from magnets import *
A=np.array([.77,-2.30,2.59,.06,1.18,5.15]); B=np.array([.78,-1.6,2.25,.76,.35,1.71]); D=np.array([-.18,-.91,2.24,1.51,.91,2.67]); C=np.array([-.29,-1.26,2.57,.15,.11,5.91]); F=np.array([.15,-.71,2.1,2.24,.63,1.44]);
top=np.array([-.27,-.012,.596]); cups=np.array(list(sites(top)))
widths=[.05,.075,.12]
def closest(q0,q,w=.12):
 f=fk(np.linspace(q0,q,31))[0];p=f[:,:,3];x=f[:,:,0];d=1
 for s in [-.5,.5]:
  y=p+(w+.01)*s*x; a=np.linalg.norm(y[:,None]-(cups-.04*Z),axis=-1);d=min(d,np.min(a))
 return round(1000*d)
if __name__=='__main__':
 for m in [A,B,C,D,F]:
  print('q',m.round(2),'stand mm',[(blocked(z,.12,m,.12) or closest(z,m)) for z in [rest,INSPECT,A,B,C,D,F]])
  for i in [9,10,14]:
   u=direction(np.deg2rad(102));b=np.deg2rad(69);R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u); w=.062; g=offset(w)+Z*.017; eye=cap(w,73,g); pos=cups[i]+u*.125-R@eye-Z*.00075;h=ik(pos,R)[0];print(i,'guard',blocked(m,.12,h,.12) or closest(m,h),end=' ')
  print()
