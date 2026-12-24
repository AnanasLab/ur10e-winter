from measure import *
from magnets import pole, sockets, in_hand
from motion import fk,offset
from hang import cap
import time

def timing():
 t=[]
 for i in range(17,29):
    o,S,_=read(i);t0=time.monotonic();vs=cameras(o);top=crown(vs);cs=sockets(vs,top);t1=time.monotonic();p,a=find_star(vs);t2=time.monotonic();ev=[evidence(c) for c in vs];t3=time.monotonic();pr=spheres(ev,.79);t4=time.monotonic();ps=[pole(vs,q) for q,_ in pr];t5=time.monotonic();t.append(np.diff([t0,t1,t2,t3,t4,t5]))
 print('ms max',np.round(np.max(t,axis=0)*1e3,1),'median',np.round(np.median(t,axis=0)*1e3,1))
def grip():
 e=[];miss=[]
 for file in sorted(Path('data').glob('*-seen.pkl')):
    if file.name.split('-')[0] not in ('fir','berries','cones','sprig'):continue
    o,R,(k,w,b,cup,tcp)=read(file.stem);g=offset(w)+Z*.017
    v=cameras(o);m=cap(w,b,g);p=in_hand(v,tcp,g,m)
    t=R[k];gt=t[:3,3]+t[:3,2]*(w/2+.00788);d=tcp[:3,:3].T@(gt-tcp[:3,3])
    if p is None:miss.append((file.stem,np.round(1e3*(d-m),2).tolist()));continue
    e.append([np.linalg.norm(d-m),np.linalg.norm(d-p)])
    if e[-1][-1]>.0025:print('hand outlier',file.stem,(1000*(p-d)).round(2))
 print('hand',len(e),'err mm distribution median p90 max raw vs calibrated',np.percentile(np.array(e)*1e3,[50,90,100],0).round(2).tolist(),'miss',miss)
if __name__=='__main__':
 timing();grip();assess(fn=lambda ev,h:spheres(ev,.79),limit=1.)
