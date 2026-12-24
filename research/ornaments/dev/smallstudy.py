from standstudy import *
import inspect
from sorbonne_control.control import target
g=motion.check=Guard(stand_margin=.005,self_margin=.007)
ref=inspect.getsource(hang.grab)
for w in [.045,.05,.055]:
 for length in [.017,.021,.022,.023,.024,.025,.026]:
    src=ref.replace('Z * 0.017',f'Z * {length}');ns={};exec(src,hang.__dict__,ns);grab=ns['grab']
    for t in (True,False):
        p=np.array([.39,.205,w/2]);take,_=evaluate(grab(rest,p,hang.AZ,.013,t))
        if take:
            path,opening,origin,beta=take
            ranges=[round(g.inspect(target(path[-1],val))[0]*1e3,2) for val in [opening,w,w-.004,w-.01,w-.015,0]]
            hits=[not bool(g.path(target(path[-1],opening),target(path[-1],val))) for val in [w,w-.004,w-.01,w-.015,0]]
            print(int(w*1000),round(length*1000),'transfer' if t else 'direct  ',beta,'gap',*ranges,'safe',''.join('.' if h else 'x' for h in hits))
        else:print(int(w*1000),round(length*1000),'transfer' if t else 'direct  ','none')
