from pathlib import Path
base=Path('dev/fir_sync')
def edit(f,a,b):
 p=base/(f+'.py');s=p.read_text();assert s.count(a)==1,(f,a,s.count(a));p.write_text(s.replace(a,b))
edit('agent','self.side = self.corner = None','self.side = self.rear = None')
edit('agent','self.corner is not None and (p[1] < 0.035 or p[0] + span > self.corner)','self.rear is not None and p[1] < self.rear')
edit('agent','stations(p, near, plan, self.corner)','stations(p, near, plan, self.rear)')
edit('agent','self.corner is not None and p[0] + span > self.corner','self.rear is not None and p[1] < self.rear')
edit('agent','''            # No contact made. If the star is in the front-right corner,
            # confine grasps and handoffs to the opposite part of the table.
            x, y, _ = pose[0]
            if x < 0.49 or y > -0.10:
                return
            self.corner = x - 0.21''','''            # Untouched star by the front rim. Confine all grasps and
            # handoffs to a separate strip at the back. Allow for the
            # points of the star, the angled tool and the open pads.
            x, y, _ = pose[0]
            if y > -0.13 or x < 0.35:
                return
            self.rear = max(0.10, y + 0.27)''')
edit('hang','def stations(p, others, plan, corner=None):','def stations(p, others, plan, rear=None):')
edit('hang','if corner is not None and q[0] + 0.025 > corner:','if rear is not None and q[1] < rear:')
for p in base.glob('*.py'):compile(p.read_text(),str(p),'exec')
