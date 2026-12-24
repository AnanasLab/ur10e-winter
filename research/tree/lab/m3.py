from pathlib import Path
m=Path('archive/v2/motion.py').read_text();k=Path('lab/kin.py').read_text();sl=Path('lab/slant.py').read_text()
s=m[:m.index('def ik(')].replace('from scipy.spatial.transform import Rotation','from numpy.linalg import norm')+k[k.index('def guess('):k.index('if __name__')]+'''
WIDTH = .046


def times(q):
    # Measured turn limits and the TCP limit for a rest-to-rest cubic.
    a = np.linspace(0,1,33)[None,:,None]
    path = (q[:-1,None,:]+a*a*(3-2*a)*np.diff(q,axis=0)[:,None,:]).reshape(-1,6)
    t = fk(path,0)['tcp'][:,:3,3].reshape(-1,33,3)
    dist = norm(np.diff(t,axis=1),axis=2).max(1)*32
    span = abs(np.diff(q,axis=0)).max(1)
    dt = np.maximum.reduce((8.61*span,np.sqrt(3.35*span),dist/.076,np.full_like(dist,.12)))
    return np.cumsum(np.ceil(dt/.008))*.008


'''+m[m.index('def perch('):m.index('def stroke(')]+m[m.index('# Conservative'):m.index('    def choices')]+m[m.index('    def close'):]+ '\n\n'+sl[sl.index('def poses('):]
s=s.replace('Guard(stand_margin=.001)','Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)').replace('low=.006+', 'low=.010+').replace('    return np.min(errs)','''    # Allow for the bundle exiting the forearm, then sagging towards the plate.
    fa,pl = INV@arm['forearm_link'],INV@arm['tool0']
    a = (fa@[.071,-.087,.507,1.])[:,:3] - np.r_[tree,0.]
    b = (pl@[.109,-.078,-.003,1.])[:,:3] - np.r_[tree,0.]
    for t in (0.,.3,.6,1.):
        wire = (1-t)*a+t*b-.28*t*(1-t)*Z
        errs.append(gap(wire,.010))
    return np.min(errs)''')
s=s.replace('def clear(q, tree, flip=1):','def clear(q, tree):').replace('    path = np.linspace(q[:-1],q[1:],19).reshape(-1,6)','    path = q if len(q)==1 else np.linspace(q[:-1],q[1:],16).reshape(-1,6)')
s=s.replace('path=np.vstack((v,v))\n            if g.fail(path) or clear(path,tree)<.006: continue','path=v[None]\n            if g.guard.path(target(v,WIDTH),target(v,WIDTH)) or clear(path,tree)<.006: continue')
s=s.replace('(.58,.38)]','(.58,.38),(.80,r),(.70,.45),(.70,-.45)]').replace('(-.63,0.),','(-.63,0.),(-.65,t),(-.49,t*.55),(.39,t),').replace('def angs(a,b,side,tree,debug=False):','def angs(a,b,side):').replace('angs(a,b,side,tree)','angs(a,b,side)')
Path('proj/motion.py').write_text(s)
