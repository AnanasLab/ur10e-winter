from pathlib import Path
import shutil
base=Path('dev/spruce');shutil.copytree('dev/larch',base,dirs_exist_ok=True)
def change(name,a,b):
 p=base/f'{name}.py';s=p.read_text();assert s.count(a)==1,(name,a,s.count(a));p.write_text(s.replace(a,b))
change('planner','import numpy as np','import time\nimport numpy as np')
change('planner','def star_plan(q0, p, a, top, cups):', '''def star_plan(q0, p, a, top, cups):
    # Near the rim, a high vertical transfer can force the forearm outside
    # the stand. A lower pregrasp/exit and shallower pitch can be feasible.
    for high, lift, release, tilts in [(0.18, 0.22, 0.255, [24, 33, 18, 42]),
                                       (0.14, 0.14, 0.235, [22, 18, 16, 24, 33])]:
        yield q0, 0.064
        plan = yield from star_path(q0, p, a, top, cups, high, lift, release, tilts)
        if plan:
            return plan


def star_path(q0, p, a, top, cups, high, lift, release, tilts):''')
change('planner','for b in [24, 33, 18, 42]','for b in tilts')
change('planner','(0.18, 0.070, 0, 0.082, 0.22)','(high, 0.070, 0, 0.082, lift)')
change('planner','top + 0.255 * Z','top + release * Z')
change('planner','    for i in np.argsort(score):','''    started = time.monotonic()
    for i in np.argsort(score):
        if time.monotonic() - started > 0.045:
            yield q0, 0.064
            started = time.monotonic()''')
change('agent','        self.side = None','        self.side = self.corner = None')
change('agent','                if failures(p) >= (1 if direct else 2):','''                if self.corner is not None and (p[1] < 0.035 or p[0] + span > self.corner):
                    continue
                if failures(p) >= (1 if direct else 2):''')
change('agent','for put in islice(stations(p, near, plan), 3):', '''for put in islice(stations(p, near, plan, self.corner), 3):''')
change('agent','            self.p = p\n            retry', '''            if self.corner is not None and p[0] + span > self.corner:
                continue
            self.p = p
            retry''')
change('hang','def stations(p, others, plan):','def stations(p, others, plan, corner=None):')
change('hang','        if clearance(q, others, direction(AZ)) < 0.035:', '''        if corner is not None and q[0] + 0.025 > corner:
            continue
        if clearance(q, others, direction(AZ)) < 0.035:''')
f=base/'agent.py';s=f.read_text();before=s.index("        yield self.o['q'], 0.064\n        path = star_plan");after=s.index('        for _ in range(13):',before)
block=s[before:after].split('            return\n',1)[1]
s=s[:before]+'''        path = yield from star_plan(self.o['q'], *pose, self.top, self.cups)
        if path is None:
            # No contact made. If the star is in the front-right corner,
            # confine grasps and handoffs to the opposite part of the table.
            x, y, _ = pose[0]
            if x < 0.49 or y > -0.10:
                return
            self.corner = x - 0.21
            yield from self.go(rest, 0.075)
            reserve = 55
        else:
'''+''.join('    '+line for line in block.splitlines(keepends=True))+s[after:]
f.write_text(s)
for p in base.glob('*.py'):compile(p.read_text(),str(p),'exec')
