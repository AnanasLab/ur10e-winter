from sorbonne_control import Env
from sorbonne.lead import *
from sorbonne_control.tasks import make
from sorbonne_control.control import HOME
from pathlib import Path
Path('demo').mkdir(exist_ok=True)
with Env(quality='off') as e:
 e.reset(make('snowmen',0).props())
 j=[];v=[]
 for i in range(150):
    m=e.scene.truth['lead']; w=knots(m)
    j.append(np.linalg.norm(m[1:,:3,3]-m[:-1,:3,3]-(m[1:,:3,0]+m[:-1,:3,0])*(STEP/2),axis=1).max())
    v.append(w)
    e.advance()
 print('gap',max(j),'shape',np.round(v[-1][::3],3))
 assert max(j)<.00025
 np.savez('demo/reset.npz',q=[HOME]*len(v),lead=v)
