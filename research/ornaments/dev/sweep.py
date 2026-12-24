from data import *
from vision import cameras,crown
from hang import *
from magnets import sites,in_hand

def route(name):
 o,R,(k,w,b,cup,tcp)=read(name+'-seen'); vs=cameras(o); top=R['leader'][:3,3]+Z*.596
 cup=read(name+'-check')[2][-2]
 g=offset(w)+Z*.017; eye=in_hand(vs,tcp,g,cap(w,b,g));it=contact(INSPECT,[(cup,1.)],top,w,eye)
 try:
    while True:next(it)
 except StopIteration as e: target,bridge,path=e.value
 print(name,'target',target.round(4),'width',w,'q0',path[0].round(2),'q1',path[1].round(2),'via',bridge[-1].round(2),'delta',np.round(path[0]-bridge[-1],2))
 q=np.linspace(bridge[-1],path[0],60);f=fk(q)[0]; ctr=f[:,:,3]+f[:,:,:3]@g
 print('path',np.round(ctr[::7]*1000).astype(int).tolist())
 for key,t in R.items():
    p=t[:3,3]
    if key.startswith(('noel','ball')) and p[0]<0:
        d=np.linalg.norm(ctr-p,axis=1);j=d.argmin()
        if d[j]<.11:print('closest',key,round(d[j],3),'at',j,'p',p.round(3))
if __name__=='__main__':
 for name in ['sprig-18-6','sprig-18-5','fir-17-6']:
  try:route(name)
  except Exception as e:print(e)
