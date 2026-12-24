from edge import *
from paths import closest
from magnets import sites

def inspect(w,top,i,yaw,b,delta,L):
 c=np.array(list(sites(top))); target=c[i]; eye=cap(w,73,offset(w)+Z*.017)
 u=direction(np.deg2rad(yaw));d=direction(np.deg2rad(delta+yaw));b=np.deg2rad(b);R=grasp(-np.cross(Z,u),-np.cos(b)*Z-np.sin(b)*u)
 p=target-R@eye-Z*.00075; q,h=ik(np.vstack([p,p+L*d]),R)
 start=rest if i==2 else NORTH;v=w+.025
 err=not(valid(q) and valid(h)) or blocked(q,w,q,v) or blocked(h,v,q,v) or blocked(start,w,h,w) or blocked(h,v,start,v)
 if err:return str(err)
 a=np.vstack([np.linspace(start,h,60),np.linspace(h,q,26)]);f=fk(a)[0];g=offset(w)+Z*.017;ctr=f[:,:,3]+f[:,:,:3]@g
 j={2:1,11:10,15:14}[i];
 def nearest(centres,objects):
    ds=np.linalg.norm(centres[:,None]-objects,axis=-1);return round(ds.min()*1000),np.argmin(ds)//len(objects),np.argmin(ds)%len(objects)
 jaw=np.vstack([ctr+f[:,:,0]*k*(v+.01)/2-f[:,:,2]*r for k in [-1,1] for r in [-.016,.00,.025,.055,.085]])
 return 'to ball '+str(nearest(ctr,[c[j]-Z*.041]))+' to cup '+str(nearest(ctr,[c[j]]))+' | pads to ball '+str(nearest(jaw,[c[j]-Z*.041]))+' to cup '+str(nearest(jaw,[c[j]]))
if __name__=='__main__':
 for w in [.055,.08]:
  for i,yaw,b in [(2,4,65),(11,94,65),(15,98,69)]:
   for delta in [0,12,24,36]:print(w,i,delta,inspect(w,np.array([-.27,-.012,.596]),i,yaw,b,delta,.125))
