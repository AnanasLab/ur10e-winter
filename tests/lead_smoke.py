from sorbonne_control import Env
from sorbonne.lead import *
from sorbonne_control.control import *
from sorbonne_control.tasks import make
import sys
from pathlib import Path
out=Path('demo');out.mkdir(exist_ok=True)
with Env(quality='off') as e:
 e.reset(make('snowmen',0).props())
 for j in range(5):
    m=e.scene.truth['lead']; w=knots(m); pins=ends(e.controller.frames)
    print(e.tick,np.linalg.norm(w[[0,-1]]-pins,axis=1),np.linalg.norm(np.diff(w,axis=0),axis=1).sum(), np.round(w[::3],3),flush=True)
    e.advance(30)
 print('contacts',set(k for t,k in e.contact_events if 'lead' in str(k)))
