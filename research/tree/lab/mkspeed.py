from pathlib import Path
import shutil
v=Path('archive/v5');d=Path('archive/fast5');d.mkdir(exist_ok=True)
for n in ('vision','agent'):shutil.copy(v/(n+'.py'),d)
s=(v/'motion.py').read_text()
s=s.replace('    def fail(self,q):','''    def obstructed(self,q):
        x = target(q,WIDTH)
        return self.guard.path(x,x)

    def fail(self,q):''')
s=s.replace('not g.guard.path(target(q1[j],WIDTH),target(q1[j],WIDTH))','not g.obstructed(q1[j])')
s=s.replace('            path=np.vstack((g.look[side],q0[i]))','''            if g.obstructed(q0[i,1]) or g.obstructed(q0[i,0]):continue
            path=np.vstack((g.look[side],q0[i]))''')
s=s.replace('if g.fail(path) or clear(path,tree)<.006','if clear(path,tree)<.006 or g.fail(path[::-1])')
s=s.replace('if g.fail(q) or clear(q,tree)<.006:continue','''if clear(q,tree)<.006 or any(g.obstructed(t) for t in q[2:-1]):continue
            if g.fail(q[1:]):continue''')
(d/'motion.py').write_text(s)
