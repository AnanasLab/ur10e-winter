from sorbonne_control import Env
from sorbonne.lead import *
from sorbonne.model import *
with Env(quality='off') as e:
    e.reset()
    seq=[]
    for i in range(70):
        e.advance()
        seq.append(knots(e.scene.truth['lead']))
    trial=np.asarray(seq)
    print(trial[45][::2],flush=True)
    mid=trial[13,8].copy()
    mid[2]+=.5*9.81*(.102**2)
    print('release',mid)
    e.reset([sphere('probe',mid,.018,mass=.014)])
    forces=[];delta=[];others=[]
    def record(s):
        for h in s['contacts']:
            if 'probe' in (h['a'],h['b']):
                if 'lead_' in str(h):
                    forces.append(h['normal_N'])
                else:others.append((h['a'],h['b']))
    e.scene.monitor=record
    for i in range(25):
        e.advance()
        delta.append(np.linalg.norm(knots(e.scene.truth['lead'])-trial[i],axis=1).max())
    state=e.scene.truth['objects']['probe']
    print('contacts',len(forces),'max N',max(forces,default=0),'delta cable m',max(delta),'ball xy speed',np.linalg.norm(state['velocity'][:2]),'other',set(others))
    assert max(forces,default=0)>0 and max(delta)>.001 and np.linalg.norm(state['velocity'][:2])>.01 and not others
