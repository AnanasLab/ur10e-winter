from pathlib import Path
f=Path('project/vision.py');s=Path('versions/b/vision.py').read_text()
s=s.replace('for scale in [8,4,2,1.5]:','for scale in [2.5,1.4,1.2]:').replace('@A+np.eye(3)*.1','@A+np.eye(3)*.4')
s=s.replace('    n:int\n','    n:int\n    retry:bool=False\n')
f.write_text(s)
f=Path('project/plan.py');s=Path('versions/b/plan.py').read_text()
s=s.replace('def staging(','''def closed(p,w):
    # The nose or rim can stick out beyond the narrow pad. Approach open to
    # the whole silhouette, close to the round core (actual travel stops at contact).
    return 39. if not p.up and p.f in KEYS[2:] else w-6.5

def staging(''')
s=s.replace('    axis=R[:,:,0]@p.r','''    if p.retry and not p.up and not relocate:
        # Same extra roll at both contacts preserves the planned object rotation.
        spin=rz(k*16*DEG)
        R=R@spin;T=T@spin
    axis=R[:,:,0]@p.r''')
s=s.replace('    d=np.minimum(depth,(p.c[2]-2.2-13.5*abs(R[:,2,1]))/(-R[:,2,2]))\n    delta=(d-edge(w))','''    if not p.up and p.f in KEYS[2:]:
        offset[:]=0
        if p.f=='hat' or p.theta>110:depth=10
    low=13.5*abs(R[:,2,1])+(w/2+9.5)*abs(R[:,2,0])
    d=np.minimum(depth,(p.c[2]-2.2-low)/(-R[:,2,2]))
    delta=d-edge(np.minimum(w,46) if closed(p,55)==39 else w)''')
s=s.replace('3.8+13.5*abs(T[:,2,1])-d*T[:,2,2]','3.8+13.5*abs(T[:,2,1])+(w/2+9.5)*abs(T[:,2,0])-d*T[:,2,2]')
s=s.replace('.001*(w-6.5)', '.001*closed(p,w)')
f.write_text(s)
