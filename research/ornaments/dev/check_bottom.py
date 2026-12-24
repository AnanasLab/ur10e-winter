import sys
sys.path.insert(0,'dev/spruce')
from hang import *
from magnets import sites, in_hand
from data import read
from vision import cameras

def evaluate(gen):
 parts=[]
 while True:
  t=time.monotonic()
  try:next(gen)
  except StopIteration as e:
   parts.append(1e3*(time.monotonic()-t));return e.value,parts
  parts.append(1e3*(time.monotonic()-t))

def attempt(x,w,eye,i=2,debug=False):
 top=np.array([x,-.012,.596]);cups=np.array(list(sites(top)));p=cups[i];r=w/2;g=offset(w)+Z*.017;v=w+.025
 result,dt=evaluate(contact(INSPECT,[(p,1.3)],top,w,eye))
 if not result:return 'X'
 _,bridge,path=result
 carry=[bridge[-1] if bridge else INSPECT,*path[:6]];back=[*path[6:],bridge[-1] if bridge else rest]
 f=lambda pts:fk(np.concatenate([np.linspace(u,v,33) for u,v in zip(pts,pts[1:])]))[0]
 F=f(carry);G=f(back);c=F[:,:,3]+F[:,:,:3]@g; yaw=np.rad2deg(np.arctan2(-F[-1,1,2],-F[-1,0,2]))
 if debug:print('centre',np.round(1000*c[::33]).astype(int).tolist())
 near=np.array([[.025,.165,.0425],[.025,.12,.0475],[.015,.15,.046],[.040,.185,.045]])
 def fingers(H,width):
    xx=H[:,:,3]+H[:,:,:3]@offset(w);return np.concatenate([xx+H[:,:,0]*k*(width+.012)/2-H[:,:,2]*r for k in (-1,1) for r in (-.023,0,.022,.044,.066)])
 f0=fingers(F,w);f1=fingers(G,v)
 def margin(cc,obs,rd):return np.min(np.linalg.norm(cc[:,None]-obs,axis=2))-rd
 def floor(cc,r):return np.min(np.linalg.norm(cc[:,None]-near,axis=2)-near[:,2])-r
 upper=cups[[7,8,9]]-.0555*Z;adj=cups[[1,3]]-.0555*Z
 ff=np.vstack([f0,f1]);above=min(margin(c,upper,r+.0475),margin(ff,upper,.063))
 neigh=min(margin(c,adj,r+.0475),margin(ff,adj,.063))
 if debug:print('low/approach/back,upper,adjacent')
 return '%3d° z%3d '%(round(yaw),round(1000*c[32,2]))+' '.join('%3d'%round(v*1000) for v in (floor(c,r),floor(f0,.015),floor(f1,.015),above,neigh))

if __name__=='__main__':
 o,R,(k,w,b,cup,tcp)=read('spruce-514-1-seen');g=offset(w)+Z*.017;q=cap(w,b,g);eye=in_hand(cameras(o),tcp,g,q)
 for h in [-.02,-.08,-1.0]:
  print('threshold',h)
  import inspect
  src=inspect.getsource(dock).replace('> -0.02',f'> {h}')
  exec(src,contact.__globals__)
  print('514',attempt(-.294,w,eye,debug=True))
  for w1 in [.045,.055,.065,.075,.085,.095]:
    p=cap(w1,73,offset(w1)+Z*.017)
    print(int(w1*1000),' | '.join(attempt(x,w1,p) for x in [-.294,-.270,-.251]))
