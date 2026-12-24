"""Geometric reach of small ornaments in the rear lane, using only calibrated geometry."""
from standstudy import *
import inspect
from sorbonne_control.control import target

g=motion.check=Guard(stand_margin=.005,self_margin=.007)
ref=inspect.getsource(hang.grab)
for w in [.045,.05,.055,.06,.065,.09]:
 for length in [.017,.018,.019,.020,.021,.022,.023]:
    src=ref.replace('Z * 0.017',f'Z * {length}')
    ns={};exec(src,hang.__dict__,ns);grab=ns['grab']
    lst=[];hits=[];ranges=[]
    for x in np.linspace(.24,.54,9):
        p=np.array([x,.205,w/2]);take,_=evaluate(grab(rest,p,hang.AZ,.013));take2,_=evaluate(grab(rest,p,hang.AZ,.013,True));
        lst.append('X' if not take else str(int(take[-1])))
        if take:
            path,opening,origin,beta=take
            ranges.append(round(min(g.inspect(target(path[-1],val))[0]*1e3 for val in [opening,w,0]),2))
            hits.append(int(bool(g.path(target(path[-1],opening),target(path[-1],0)))))
    print(int(w*1000),round(length*1000),'ok',9-lst.count('X'),'closed-fail',sum(hits),'min',min(ranges,default=-1),' '.join(lst))
