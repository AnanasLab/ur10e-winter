"""Minimise the standalone zip and retain readable project sources."""
from pathlib import Path
import os, numpy as np
s=Path(os.environ['S'])
d=s/'work';d.mkdir(exist_ok=True)
for file in (s/'versions/d').glob('*.py'):
    text=file.read_text()
    if file.name=='arm.py':
        text=text.replace('target, MIN, MAX, Guard','MIN, MAX').replace('UP=np.array([0.,0.,1.])\n','')
        text=text[:text.index('def poses(')]+text[text.index('def times('):]
        text=text.replace('    dq=np.diff(q,axis=0);','    """Stop at every knot; bound joint rate, acceleration and TCP speed for the cubic."""\n    dq=np.diff(q,axis=0);')
        text=text.replace('def edge(w):return', 'def edge(w):\n    """Offset of the leading pad edge from TCP as the linkage moves, in mm."""\n    return ')
    if file.name=='plan.py':
        text=text.replace('from arm import Q0,X,Y,Z,DEG,ry,rz,frame,tool,edge,ik,poses,target,Guard,times,fk','from sorbonne_control.control import Guard, target\nfrom arm import Q0,Y,Z,DEG,ry,rz,frame,tool,edge,ik,fk')
        text=text.replace('l=solve(A,R);r=solve(B,T)','pick=solve(A,R);place=solve(B,T)').replace('isfinite(l+r)','isfinite(pick+place)').replace('dist(l-Q0)+dist(r-Q0)','dist(pick-Q0)+dist(place-Q0)').replace('dist(l-r)','dist(pick-place)').replace('x,j,inv=np.unique','_,j,inv=np.unique')
        text=text.replace('        path=np.vstack([Q0,', '        path=np.vstack([Q0,')
    if file.name=='agent.py':
        text=text.replace('from plan import Planner, HEIGHT, KEYS, closed','from plan import Planner, closed').replace('from vision import views,','from vision import HEIGHT, KEYS, views,')
    if file.name=='vision.py':
        imp='from dataclasses import dataclass\nfrom functools import lru_cache\n'
        text=text.replace(imp,'').replace('from pathlib import Path',imp+'from pathlib import Path')
        text=text.replace('TABLE,X,Y,Z','TABLE,Z').replace('np.roll(rr,l) for l in','np.roll(rr,shift) for shift in')
        text=text.replace("*(.01 if not k.startswith('v_') else 1.)",'*.01').replace('self.g=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)','').replace('v.g.shape','v.im.shape[:2]')
        text=text.replace('def __init__(self,v,ctr,radius=64):','def __init__(self,v,ctr):').replace('        self.step=.8\n        m=int(radius/self.step);self.m=m\n','')
        text=text.replace('        self.h=h;self.area=np.pi*np.mean(h)**2\n','').replace('        self.xy=h@DIR/len(DIR)*2\n','')
        text=text.replace('def detect(cams):return [fit(cams,np.r_[p[:2],26.]) for p in find(cams)]\n','')
        text=text.replace('    return CAD[f]', '    # Flatten the normal quantised to a 65³ lattice with the origin at (32,32,32).\n    return CAD[f]')
        text=text.replace('    step=2','    """Peak detection on a plane passing through the rounded cores of the parts."""\n    step=2').replace('    a=np.array([[0,0,HEIGHT[f],.16]])','    """Resting inclinations from Isaac plus a uniform azimuth sweep on the table."""\n    a=np.array([[0,0,HEIGHT[f],.16]])')
    (d/file.name).write_text(text)
with np.load(s/'versions/d/guide.npz') as data:
    np.savez_compressed(d/'guide.npz',**{k:data[k] for k in data if not k.startswith('v_')})
(d/'rest.npz').write_bytes((s/'versions/d/rest.npz').read_bytes())
